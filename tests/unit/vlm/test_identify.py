"""Identificação de objeto (PRD 5.13, RF-23/RF-24) com detector/embedders/VLM fakes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.db.repo_identify import IdentificationRepo
from ctrlf.detect.base import Detection
from ctrlf.detect.fake import FakeDetector
from ctrlf.embed.base import l2_normalize
from ctrlf.errors import AppError
from ctrlf.eval.calibration import IsotonicCalibrator
from ctrlf.schemas.identify import Candidate, IdentifyRequest
from ctrlf.schemas.primitives import ErrorCode, new_video_id
from ctrlf.schemas.videos import VideoSource, VideoStatus
from ctrlf.vlm import get_vlm_chain
from ctrlf.vlm.fake import FakeVLM
from ctrlf.vlm.identify import (
    OUT_OF_VOCAB_WARNING,
    IdentifyService,
    RawVerdict,
    confidence_level,
    crop_with_margin,
    decide,
    fallback_window,
    parse_verdict,
    search_links,
    select_box,
    vocab_dir,
)
from ctrlf.vlm.zeroshot import (
    PROMPT_TEMPLATE,
    VocabEntry,
    ZeroShotClassifier,
    load_vocabulary,
    normalize_label,
    read_coco_tsv,
    read_objects_txt,
    softmax,
)
from tests.conftest import FIXTURES

VIDEO = FIXTURES / "sample_3scenes.mp4"
VOCAB = [VocabEntry("caneca", "mug"), VocabEntry("garrafa", "bottle"), VocabEntry("faca", "knife")]


# ------------------------------------------------------------------ embedders determinísticos
class LabelTextEmbedder:
    """Cada prompt "uma foto de X" vira o eixo do índice de X no vocabulário."""

    slug = "label-onehot"
    revision = "test-rev"
    dim = 8
    logit_scale = 20.0

    def __init__(self, vocab: Sequence[VocabEntry]) -> None:
        self.index = {PROMPT_TEMPLATE.format(label_pt=e.label_pt): i for i, e in enumerate(vocab)}
        self.calls = 0

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, self.index[text]] = 1.0
        return out


class FixedImageEmbedder:
    """Imagem sempre mais parecida com o eixo ``target`` (e um pouco com ``second``)."""

    slug = "fixed"
    revision = "x"
    dim = 8

    def __init__(self, target: int, second: int) -> None:
        self.vec = np.zeros((1, self.dim), dtype=np.float32)
        self.vec[0, target], self.vec[0, second] = 0.9, 0.4

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        return l2_normalize(np.repeat(self.vec, len(frames_rgb), axis=0))

    def unload(self) -> None:
        return None


def zeroshot(tmp_path: Path, target: int = 1, second: int = 0) -> ZeroShotClassifier:
    return ZeroShotClassifier(
        VOCAB, LabelTextEmbedder(VOCAB), FixedImageEmbedder(target, second), tmp_path / "cache"
    )


# ------------------------------------------------------------------ vocabulário
def test_vocabulary_files_are_complete_and_unique(settings: Settings) -> None:
    vdir = vocab_dir(settings)
    coco = read_coco_tsv(vdir / "coco80_ptbr.tsv")
    objects = read_objects_txt(vdir / "objects_ptbr.txt")
    assert len(coco) == 80
    assert coco[0] == VocabEntry("pessoa", "person")
    assert {"cup", "cell phone", "dining table", "tv", "hair drier"} <= {e.label_en for e in coco}
    assert 280 <= len(objects) <= 400
    pt = [normalize_label(e.label_pt) for e in coco + objects]
    assert len(pt) == len(set(pt)), "rótulos PT duplicados entre os arquivos"
    assert all(e.label_pt and e.label_en for e in coco + objects)
    assert len(load_vocabulary(vdir)) == len(coco) + len(objects)


def test_load_vocabulary_dedupes_with_coco_precedence(tmp_path: Path) -> None:
    (tmp_path / "coco80_ptbr.tsv").write_text("label_en\tlabel_pt\ncup\txícara\n", encoding="utf-8")
    (tmp_path / "objects_ptbr.txt").write_text(
        "# comentário\nXícara\tteacup\ncopo\tglass\n\n", encoding="utf-8"
    )
    vocab = load_vocabulary(tmp_path)
    assert vocab == [VocabEntry("xícara", "cup"), VocabEntry("copo", "glass")]


# ------------------------------------------------------------------ zero-shot
def test_softmax_is_stable_and_normalized() -> None:
    p = softmax(np.array([1000.0, 1000.0, 0.0]))
    assert p.sum() == pytest.approx(1.0) and p[0] == pytest.approx(0.5)


def test_zeroshot_ranks_and_caches_text_embeddings(tmp_path: Path) -> None:
    clf = zeroshot(tmp_path)
    crop = np.zeros((10, 10, 3), dtype=np.uint8)
    cands = clf.classify(crop, top_k=2)
    assert [c.label_pt for c in cands] == ["garrafa", "caneca"]
    assert cands[0].label_en == "bottle"
    # prob = softmax(20 · cos) sobre os 3 rótulos
    cos = np.array([0.4, 0.9, 0.0]) / np.linalg.norm([0.9, 0.4])
    expected = softmax(20.0 * cos)
    assert cands[0].prob == pytest.approx(expected[1], rel=1e-5)
    assert clf.cache_path.exists() and "test-rev" in clf.cache_path.name
    # segundo classificador: lê o cache, não recalcula o texto
    again = zeroshot(tmp_path)
    assert again.classify(crop, 1)[0].label_pt == "garrafa"
    assert again.text_embedder.calls == 0  # type: ignore[attr-defined]


def test_zeroshot_cache_write_does_not_collide_or_break_identify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressão: o temporário tinha nome fixo (``*.tmp.npz``); duas requisições simultâneas (ou
    um temporário órfão) colidiam e a falha ao gravar o cache derrubava o /identify com 500."""
    clf = zeroshot(tmp_path)
    clf.cache_path.parent.mkdir(parents=True)
    clf.cache_path.with_suffix(".tmp.npz").mkdir()  # "ocupado" por outro escritor
    crop = np.zeros((10, 10, 3), dtype=np.uint8)
    assert clf.classify(crop, 1)[0].label_pt == "garrafa"
    assert clf.cache_path.is_file()

    other = zeroshot(tmp_path / "other")

    def locked(self: Path, target: Path) -> Path:
        raise PermissionError("arquivo em uso")  # Windows: destino aberto por outro leitor

    monkeypatch.setattr(Path, "replace", locked)
    assert other.classify(crop, 1)[0].label_pt == "garrafa"  # segue sem cache
    assert list(other.cache_dir.glob("*.npz")) == []  # nenhum temporário largado


def test_zeroshot_cache_key_changes_with_vocabulary(tmp_path: Path) -> None:
    a = zeroshot(tmp_path)
    b = ZeroShotClassifier(
        VOCAB[:2], LabelTextEmbedder(VOCAB[:2]), FixedImageEmbedder(1, 0), tmp_path / "cache"
    )
    assert a.cache_path != b.cache_path


# ------------------------------------------------------------------ geometria
def test_select_box_prefers_smallest_containing() -> None:
    big = Detection(0, 0, 100, 100, "dining table", 0.9)
    small = Detection(40, 40, 60, 60, "cup", 0.6)
    other = Detection(70, 70, 90, 90, "fork", 0.99)
    assert select_box([big, small, other], 50, 50) is small
    assert select_box([big, small, other], 10, 10) is big
    assert select_box([small], 10, 10) is None


def test_fallback_window_is_25pct_square_inside_frame() -> None:
    assert fallback_window(320, 240, 160, 120) == (130.0, 90.0, 190.0, 150.0)
    x1, y1, x2, y2 = fallback_window(320, 240, 2, 238)  # canto: deslocada para caber
    assert (
        (x1, y2) == (0.0, 240.0) and x2 - x1 == pytest.approx(60) and y2 - y1 == pytest.approx(60)
    )


def test_crop_has_10pct_margin_clamped() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert crop_with_margin(frame, (100, 100, 200, 150)).shape == (60, 120, 3)
    assert crop_with_margin(frame, (0, 0, 320, 240)).shape == (240, 320, 3)


# ------------------------------------------------------------------ confiança (PRD 5.13, passo 7)
CANDS = [
    Candidate(label_pt="caneca", label_en="mug", prob=0.5),
    Candidate(label_pt="garrafa", label_en="bottle", prob=0.3),
    Candidate(label_pt="faca", label_en="knife", prob=0.1),
]


def verdict(label: str, s: float = 0.9) -> RawVerdict:
    return RawVerdict(label_pt=label, picked_from_candidates=True, self_confidence=s, rationale="r")


def test_confidence_without_vlm() -> None:
    d = decide(CANDS, None)
    assert (d.final_label_pt, d.confidence, d.warnings) == ("caneca", 0.5, ())


def test_confidence_vlm_agrees_with_top1() -> None:
    d = decide(CANDS, verdict("Caneca"))
    assert d.final_label_pt == "caneca" and d.confidence == pytest.approx(0.6 * 0.5 + 0.4 * 0.9)
    assert d.matched


def test_confidence_vlm_picks_other_candidate() -> None:
    d = decide(CANDS, verdict("garrafa"))
    assert d.final_label_pt == "garrafa"
    assert d.confidence == pytest.approx(0.6 * 0.3 + 0.4 * 0.9 * 0.8)
    assert decide(CANDS, verdict("bottle")).final_label_pt == "garrafa"  # aceita o rótulo EN


def test_confidence_vlm_out_of_list() -> None:
    d = decide(CANDS, verdict("abridor de garrafa"))
    assert d.final_label_pt == "abridor de garrafa"
    assert d.confidence == pytest.approx(0.4 * 0.9 * 0.5)
    assert d.warnings == (OUT_OF_VOCAB_WARNING,) and not d.matched


@pytest.mark.parametrize(
    ("c", "level"), [(0.70, "alta"), (0.69, "media"), (0.40, "media"), (0.39, "baixa")]
)
def test_confidence_levels(c: float, level: str) -> None:
    assert confidence_level(c) == level


def test_parse_verdict_handles_other_prefix_and_clamps() -> None:
    raw = parse_verdict(
        {
            "label_pt": "outro: saca-rolhas",
            "picked_from_candidates": True,
            "self_confidence": 1.7,
            "rationale": "x" * 300,
        }
    )
    assert raw.label_pt == "saca-rolhas" and raw.picked_from_candidates is False
    assert raw.self_confidence == 1.0 and len(raw.rationale) == 200
    with pytest.raises(ValueError):
        parse_verdict({"label_pt": " ", "picked_from_candidates": True, "self_confidence": 0.5})


def test_search_links_are_url_encoded() -> None:
    links = search_links("garrafa térmica & cia")
    assert [link.engine for link in links] == ["google", "bing", "duckduckgo"]
    assert links[0].url.startswith("https://www.google.com/search?q=")
    assert links[1].url.startswith("https://www.bing.com/search?q=")
    assert links[2].url.startswith("https://duckduckgo.com/?q=")
    for link in links:
        assert " " not in link.url and "&cia" not in link.url
        assert parse_qs(urlparse(link.url).query)["q"] == ["garrafa térmica & cia"]


# ------------------------------------------------------------------ serviço
def ready_video(conn: sqlite3.Connection, *, cloud: bool = False) -> str:
    video_id = new_video_id()
    VideoRepo(conn).create(
        video_id, source=VideoSource.UPLOAD, file_path=str(VIDEO), cloud_vlm_allowed=cloud
    )
    VideoRepo(conn).update_probe(
        video_id, duration_s=12.0, fps=10.0, width=320, height=240, has_audio=False
    )
    VideoRepo(conn).set_status(video_id, VideoStatus.READY)
    return video_id


def service(
    settings: Settings, tmp_path: Path, *, cls: str = "cup", vlm: FakeVLM | None = None, **kw
) -> tuple[IdentifyService, FakeVLM]:  # type: ignore[no-untyped-def]
    vlm = vlm or FakeVLM(
        {
            "label_pt": "garrafa",
            "picked_from_candidates": True,
            "self_confidence": 0.8,
            "rationale": "ok",
        },
        name="ollama",
    )
    chain = get_vlm_chain(
        settings.model_copy(update={"vlm_provider_chain": "ollama,none"}), providers={"ollama": vlm}
    )
    svc = IdentifyService(
        settings,
        detector=FakeDetector(cls=cls, conf=0.83),
        zeroshot=zeroshot(tmp_path),
        chain=chain,
        **kw,
    )
    return svc, vlm


def test_identify_person_no_vlm(settings: Settings, db: sqlite3.Connection, tmp_path: Path) -> None:
    """RF-24: classe person → "pessoa", confiança do detector, sem VLM e sem links."""
    svc, vlm = service(settings, tmp_path, cls="person")
    res = svc.identify(db, IdentifyRequest(video_id=ready_video(db), t=2.0, x=0.5, y=0.5))
    assert res.final_label_pt == "pessoa"
    assert res.detector_class == "person" and res.confidence == pytest.approx(0.83)
    assert res.vlm is None and res.search_links == []
    assert res.calibrated is False and res.confidence_level == "alta"
    assert vlm.calls == []
    row = IdentificationRepo(db).get(res.id)
    assert row is not None and row["provider"] == "none"


def test_identify_object_with_vlm(
    settings: Settings, db: sqlite3.Connection, tmp_path: Path
) -> None:
    svc, vlm = service(settings, tmp_path)
    vid = ready_video(db)
    res = svc.identify(db, IdentifyRequest(video_id=vid, t=5.0, x=0.5, y=0.5, top_k=3))
    assert res.box_source == "detector" and res.detector_class == "cup"
    assert (res.box.x1, res.box.y1, res.box.x2, res.box.y2) == pytest.approx((0.3, 0.3, 0.7, 0.7))
    assert [c.label_pt for c in res.candidates] == ["garrafa", "caneca", "faca"]
    assert res.vlm is not None and res.vlm.provider == "ollama" and res.vlm.picked_from_candidates
    assert res.final_label_pt == "garrafa"
    assert res.confidence == pytest.approx(0.6 * res.candidates[0].prob + 0.4 * 0.8)
    assert res.calibrated is False and len(res.search_links) == 3
    assert len(vlm.calls) == 1 and vlm.calls[0][1] == 1  # um recorte enviado
    assert "1. garrafa" in vlm.calls[0][0]
    crop = settings.crops_dir / vid / f"{res.id}.jpg"
    assert crop.is_file() and res.crop_url == f"/crops/{res.id}.jpg"
    stored = json.loads(IdentificationRepo(db).get(res.id)["result_json"])
    assert stored["final_label_pt"] == "garrafa" and stored["id"] == res.id


def test_identify_fallback_window_and_provider_none(
    settings: Settings, db: sqlite3.Connection, tmp_path: Path
) -> None:
    svc, vlm = service(settings, tmp_path)
    res = svc.identify(
        db, IdentifyRequest(video_id=ready_video(db), t=1.0, x=0.05, y=0.05, provider="none")
    )
    assert res.box_source == "fallback_window" and res.detector_class is None
    assert res.box.x1 == 0.0 and res.box.y1 == 0.0
    assert res.box.x2 == pytest.approx(60 / 320) and res.box.y2 == pytest.approx(60 / 240)
    assert vlm.calls == [] and res.vlm is None
    assert res.confidence == pytest.approx(res.candidates[0].prob)


def test_identify_invalid_vlm_json_falls_back_to_zeroshot(
    settings: Settings, db: sqlite3.Connection, tmp_path: Path
) -> None:
    svc, _ = service(settings, tmp_path, vlm=FakeVLM({}, name="ollama"))
    res = svc.identify(db, IdentifyRequest(video_id=ready_video(db), t=1.0, x=0.5, y=0.5))
    assert res.vlm is None and res.final_label_pt == res.candidates[0].label_pt
    assert any("did not match schema" in w for w in res.warnings)


def test_identify_applies_calibration(
    settings: Settings, db: sqlite3.Connection, tmp_path: Path
) -> None:
    cal = IsotonicCalibrator((0.0, 1.0), (0.0, 0.5), 100)
    svc, _ = service(settings, tmp_path, calibrator=cal)
    res = svc.identify(
        db, IdentifyRequest(video_id=ready_video(db), t=1.0, x=0.5, y=0.5, provider="none")
    )
    assert res.calibrated is True
    assert res.confidence == pytest.approx(0.5 * res.candidates[0].prob)


def test_identify_errors(settings: Settings, db: sqlite3.Connection, tmp_path: Path) -> None:
    svc, vlm = service(settings, tmp_path)
    with pytest.raises(AppError) as err:
        svc.identify(db, IdentifyRequest(video_id="vid_000000000000", t=0, x=0.5, y=0.5))
    assert err.value.code == ErrorCode.VIDEO_NOT_FOUND and err.value.status_code == 404
    vid = ready_video(db)
    with pytest.raises(AppError) as err:
        svc.identify(db, IdentifyRequest(video_id=vid, t=0, x=0.5, y=0.5, provider="gemini"))
    assert err.value.code == ErrorCode.CLOUD_NOT_ALLOWED and err.value.status_code == 403
    VideoRepo(db).set_status(vid, VideoStatus.INDEXING)
    with pytest.raises(AppError) as err:
        svc.identify(db, IdentifyRequest(video_id=vid, t=0, x=0.5, y=0.5))
    assert err.value.code == ErrorCode.VIDEO_NOT_READY and err.value.status_code == 409
    assert vlm.calls == []
