"""E4/E5 (biblioteca em processo) e E8/split do eval_golden de ponta a ponta, com fakes."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.sqlite import connect
from ctrlf.eval.experiments.lab import Lab, LabVideo
from ctrlf.eval.experiments.visual_ablations import run_e4, run_e5
from ctrlf.eval.golden import GoldenQuery, Interval
from ctrlf.pipeline import stages
from ctrlf.pipeline.index_video import execute as run
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from ctrlf.video.sampling import select_timestamps
from tests.integration.conftest import VIDEO

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def q(qid: str, text: str, type_: str, start: float, end: float) -> GoldenQuery:
    return GoldenQuery(
        qid=qid,
        query=text,
        lang="pt",
        type=type_,  # type: ignore[arg-type]
        relevant=[Interval(video_key="fixture", start=start, end=end)],
    )


GOLDEN = [
    q("g1", "vermelho", "visual", 0, 4),
    q("g2", "azul", "visual", 4, 8),
    q("g3", "verde", "visual", 8, 12),
    q("g4", "red", "visual", 0, 4),
    q("g5", "gradiente descendente", "speech", 0, 3.5),
    q("g6", "taxa de aprendizado", "speech", 4, 7.5),
    q("g7", "overfitting", "speech", 8, 11.5),
    q("g8", "vermelho gradiente", "mixed", 0, 4),
]
LIB = [LabVideo("fixture", VIDEO)]


def test_e5_sampling_variants_on_fixture(settings: Settings, tmp_path: Path) -> None:
    result = run_e5(settings, LIB, GOLDEN, tmp_path / "e5")
    m = result.metrics
    assert set(m) == {"uniform_0.5fps", "uniform_1fps", "scene_keyframes", "hybrid_0.5fps"}
    # só keyframes: 1 frame por cena (3 cenas); uniformes têm mais frames antes do dedup
    assert m["scene_keyframes"]["n_frames"] == 3.0
    assert all(v["n"] == 4.0 for v in m.values())  # só as queries visuais
    assert m["scene_keyframes"]["recall@1"] == 1.0  # fake: cor média da cena ↔ palavra
    assert all(v["storage_mb"] > 0 and v["index_s"] > 0 for v in m.values())
    assert stages.select_timestamps is select_timestamps  # amostrador restaurado
    assert result.params["fake_models"] is True


def test_e4_two_model_variants_on_fixture(settings: Settings, tmp_path: Path) -> None:
    variants = {"base": {}, "alt": {"hf_id": "google/siglip-base-patch16-256-multilingual"}}
    result = run_e4(settings, LIB, GOLDEN, tmp_path / "e4", variants=variants)
    assert result.params["alt.hf_id"] == "google/siglip-base-patch16-256-multilingual"
    assert result.params["base.hf_id"] == "google/siglip2-base-patch16-224"
    for name in variants:
        assert result.metrics[name]["recall@5"] == 1.0 and result.metrics[name]["ms_per_frame"] > 0


def test_lab_hybrid_search_uses_weights(settings: Settings, tmp_path: Path) -> None:
    lab = Lab(settings, tmp_path / "lab")
    try:
        lab.index(LIB)
        speech_only = lab.searcher("hybrid", {"visual": 0.0, "speech_sem": 1.0, "speech_bm25": 1.0})
        hits = speech_only(GOLDEN[0])  # "vermelho" não aparece na fala
        visual = lab.searcher("hybrid", {"visual": 1.0, "speech_sem": 0.0, "speech_bm25": 0.0})
        assert visual(GOLDEN[0])[0].t_best < 4.0
        assert all(h.video_key == "fixture" for h in hits)
    finally:
        lab.close()


# ---------- eval_golden: --split / --weights / --grid e8 contra a API (TestClient) ----------
def load_script(name: str) -> ModuleType:
    return import_module(f"ctrlf.eval.{name}")


@pytest.fixture
def client(settings: Settings, rt: Runtime):  # type: ignore[no-untyped-def]

    def runner(task):  # type: ignore[no-untyped-def]
        conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
        try:
            run(rt, task, conn)
        finally:
            conn.close()

    queue = InlineQueue(runner)
    app = create_app(settings, services=Services(settings, queue=queue, bus=rt.bus, store=rt.store))
    with TestClient(app) as c:
        with VIDEO.open("rb") as fh:
            res = c.post(
                "/videos/upload",
                files={"file": ("fixture.mp4", fh, "video/mp4")},
                data={"options": json.dumps({"title": "fixture"})},
            )
        assert res.status_code == 202
        queue.run_pending()
        yield c


def test_eval_golden_split_and_weights(client: TestClient) -> None:
    mod = load_script("eval_golden")
    test_qs = mod.select_split(GOLDEN, "test")
    report, runs = mod.run_eval(
        client, test_qs, ["visual", "speech", "hybrid"], 10, mod.parse_weights("1,1,0.7")
    )
    assert {r.query.qid for r in runs["hybrid"]} == {x.qid for x in test_qs}
    assert report["hybrid"]["n"] == float(len(test_qs)) < len(GOLDEN)
    lines = mod.v1_checks(report)
    assert any(line.startswith("hybrid.recall@5") for line in lines)
    with pytest.raises(ValueError):
        mod.parse_weights("1,2")


def test_eval_golden_grid_e8_on_fixture(client: TestClient) -> None:
    mod = load_script("eval_golden")
    result = mod.run_grid(client, GOLDEN, 10)
    assert len(result.details["tune"]) == 27
    assert result.params["n_tune"] + result.params["n_test"] == len(GOLDEN)
    assert isinstance(result.metrics["update_defaults"], bool)
    assert "E8: melhor no tune" in result.details["recommendation"]
