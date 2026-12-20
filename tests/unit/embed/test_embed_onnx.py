"""Runtime ONNX do SigLIP: seleção na fábrica, erros acionáveis e benchmark torch vs onnx."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ctrlf.bench.metrics import run_embed_bench, synthetic_frames
from ctrlf.config import Settings, models_for_profile
from ctrlf.embed import get_image_embedder, get_visual_text_embedder, siglip_onnx
from ctrlf.embed.fake import FakeImageEmbedder
from ctrlf.embed.siglip_onnx import META_FILE, VISION_FILE, SiglipOnnxEmbedder, providers_for
from ctrlf.embed.siglip_torch import SiglipTorchEmbedder
from ctrlf.errors import AppError
from ctrlf.vlm.zeroshot import DEFAULT_LOGIT_SCALE, resolve_logit_scale


def _real(tmp_path: Path, **kw: object) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, ctrlf_fake_models=False, **kw)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _no_runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EMBED_RUNTIME", "ONNX_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_factory_default_runtime_is_torch(tmp_path: Path) -> None:
    assert isinstance(get_image_embedder(_real(tmp_path)), SiglipTorchEmbedder)


def test_factory_selects_onnx_runtime(tmp_path: Path) -> None:
    s = _real(tmp_path, embed_runtime="onnx", onnx_dir=tmp_path / "onnx")
    img, txt = get_image_embedder(s), get_visual_text_embedder(s)
    assert isinstance(img, SiglipOnnxEmbedder) and isinstance(txt, SiglipOnnxEmbedder)
    assert img.slug == "siglip2-b16-224" and txt.device == "cpu"  # mesma coleção do torch
    assert img.directory == tmp_path / "onnx" / "siglip2-b16-224"


def test_fake_models_ignore_runtime(tmp_path: Path) -> None:
    s = Settings(_env_file=None, data_dir=tmp_path, ctrlf_fake_models=True, embed_runtime="onnx")
    assert isinstance(get_image_embedder(s), FakeImageEmbedder)


def test_missing_onnx_export_gives_actionable_error(tmp_path: Path) -> None:
    spec = models_for_profile("cpu")["visual"]
    emb = SiglipOnnxEmbedder(spec["hf_id"], spec["revision"], "siglip2-b16-224", tmp_path)
    with pytest.raises(AppError) as err:
        emb.embed_images([np.zeros((8, 8, 3), np.uint8)])
    assert "ctrlf models export --model siglip2" in (err.value.hint or "")


def test_onnx_export_of_other_revision_is_refused(tmp_path: Path) -> None:
    spec = models_for_profile("cpu")["visual"]
    emb = SiglipOnnxEmbedder(spec["hf_id"], spec["revision"], "siglip2-b16-224", tmp_path)
    emb.directory.mkdir(parents=True)
    (emb.directory / VISION_FILE).write_bytes(b"")
    meta = {"hf_id": spec["hf_id"], "revision": "0" * 40}
    (emb.directory / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(AppError, match="incompatible"):
        emb.embed_images([np.zeros((8, 8, 3), np.uint8)])


def test_onnx_embedder_exposes_logit_scale_for_zeroshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressão: com ``EMBED_RUNTIME=onnx`` o zero-shot do /identify caía na escala padrão dos
    fakes (10) em vez de ``exp(logit_scale)`` do SigLIP (~112), achatando o softmax sobre ~470
    rótulos (confiança sempre "baixa")."""

    spec = models_for_profile("cpu")["visual"]
    emb = SiglipOnnxEmbedder(spec["hf_id"], spec["revision"], "siglip2-b16-224", tmp_path)
    emb.directory.mkdir(parents=True)
    meta = {"hf_id": spec["hf_id"], "revision": spec["revision"], "logit_scale": 112.5}
    (emb.directory / META_FILE).write_text(json.dumps(meta), encoding="utf-8")

    def never(*_a: object) -> float:
        raise AssertionError("não deveria carregar o checkpoint")

    monkeypatch.setattr(siglip_onnx, "checkpoint_logit_scale", never)
    assert resolve_logit_scale(emb) == pytest.approx(112.5) != DEFAULT_LOGIT_SCALE

    # export antigo (sem o campo): lê do checkpoint fixado, uma única vez
    old = SiglipOnnxEmbedder(spec["hf_id"], spec["revision"], "siglip2-b16-224", tmp_path)
    del meta["logit_scale"]
    (old.directory / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        siglip_onnx, "checkpoint_logit_scale", lambda h, r: calls.append((h, r)) or 99.0
    )
    assert resolve_logit_scale(old) == pytest.approx(99.0)
    assert resolve_logit_scale(old) == pytest.approx(99.0)
    assert calls == [(spec["hf_id"], spec["revision"])]


def test_cpu_device_uses_cpu_execution_provider() -> None:
    assert providers_for("cpu") == ["CPUExecutionProvider"]


def test_embed_bench_reports_parity_and_speedup() -> None:
    frames = synthetic_frames(6)
    assert len(frames) == 6 and frames[0].shape == (240, 320, 3)
    out = run_embed_bench(
        {"torch": FakeImageEmbedder(), "onnx": FakeImageEmbedder()}, frames, warmup=2
    )
    assert out["onnx.cos_mean"] == pytest.approx(1.0) and out["onnx.cos_min"] == pytest.approx(1.0)
    assert out["speedup_onnx_cpu"] > 0 and out["n_frames"] == 6
