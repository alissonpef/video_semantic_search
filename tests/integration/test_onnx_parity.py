"""Paridade PyTorch vs ONNX Runtime do SigLIP 2 (critério A2.5, marcador ``slow``).

Exporta as torres para um diretório temporário com ``export_siglip`` (o mesmo código de
``ctrlf.tools.export_onnx``) e compara os embeddings L2-normalizados nas mesmas entradas.
Metas: cos_mean >= 0,999 e cos_min >= 0,995 (imagens sintéticas e textos PT/EN).
``speedup_onnx_cpu`` (meta >= 1,3) é [META]: o valor medido é impresso, não asserido.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from ctrlf.bench.metrics import run_embed_bench, synthetic_frames
from ctrlf.cli_output import write_message
from ctrlf.config import models_for_profile
from ctrlf.embed.siglip_onnx import SiglipOnnxEmbedder, export_siglip
from ctrlf.embed.siglip_torch import SiglipTorchEmbedder

pytestmark = pytest.mark.slow

SLUG = "siglip2-b16-224"
TEXTS = [
    "um cachorro correndo na praia",
    "a dog running on the beach",
    "Carro VERMELHO parado na rua",
    "a red car parked on the street",
    "slide com um gráfico de barras",
    "a slide with a bar chart",
    "pessoa cozinhando macarrão",
    "gradiente descendente",
    "x",
    "uma frase bem longa " * 20,  # truncada em 64 tokens
]


def _images() -> list[np.ndarray]:
    solid = [np.full((240, 320, 3), c, np.uint8) for c in ((220, 0, 0), (0, 0, 220), (0, 0, 0))]
    tall = np.zeros((480, 200, 3), np.uint8)
    tall[:, :100] = 255
    return [*solid, tall, *synthetic_frames(12, seed=7)]


@pytest.fixture(scope="module")
def pair(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[SiglipTorchEmbedder, SiglipOnnxEmbedder]]:
    spec = models_for_profile("cpu")["visual"]
    out: Path = tmp_path_factory.mktemp("onnx")
    export_siglip(spec["hf_id"], spec["revision"], out / SLUG)
    torch_emb = SiglipTorchEmbedder(spec["hf_id"], spec["revision"], SLUG)
    onnx_emb = SiglipOnnxEmbedder(spec["hf_id"], spec["revision"], SLUG, out)
    yield torch_emb, onnx_emb
    torch_emb.unload()
    onnx_emb.unload()


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    assert a.shape == b.shape and a.shape[1] == 768
    return np.sum(a * b, axis=1)


def test_onnx_image_parity(pair: tuple[SiglipTorchEmbedder, SiglipOnnxEmbedder]) -> None:
    torch_emb, onnx_emb = pair
    cos = _cos(torch_emb.embed_images(_images()), onnx_emb.embed_images(_images()))
    write_message(f"\nimagens: cos_mean={cos.mean():.6f} cos_min={cos.min():.6f}")
    assert cos.mean() >= 0.999 and cos.min() >= 0.995


def test_onnx_text_parity_pt_en(pair: tuple[SiglipTorchEmbedder, SiglipOnnxEmbedder]) -> None:
    torch_emb, onnx_emb = pair
    cos = _cos(torch_emb.embed_text(TEXTS), onnx_emb.embed_text(TEXTS))
    write_message(f"\ntextos: cos_mean={cos.mean():.6f} cos_min={cos.min():.6f}")
    assert cos.mean() >= 0.999 and cos.min() >= 0.995


def test_onnx_dynamic_batch(pair: tuple[SiglipTorchEmbedder, SiglipOnnxEmbedder]) -> None:
    _, onnx_emb = pair
    for n in (1, 3, 9):  # 9 > batch_size 8: dois lotes de tamanhos diferentes
        assert onnx_emb.embed_images(synthetic_frames(n)).shape == (n, 768)
    assert onnx_emb.embed_text(TEXTS[:1]).shape == (1, 768)


def test_onnx_speedup_cpu_is_reported(pair: tuple[SiglipTorchEmbedder, SiglipOnnxEmbedder]) -> None:
    """[META] speedup_onnx_cpu >= 1,3: medido e impresso; a meta não é asserida."""
    torch_emb, onnx_emb = pair
    t0 = time.perf_counter()
    report = run_embed_bench({"torch": torch_emb, "onnx": onnx_emb}, synthetic_frames(64))
    write_message(
        f"\nspeedup_onnx_cpu={report['speedup_onnx_cpu']} (meta >= 1.3)"
        f" torch={report['torch.ms_per_image']} ms/img onnx={report['onnx.ms_per_image']} ms/img"
        f" ({time.perf_counter() - t0:.0f} s)"
    )
    assert report["speedup_onnx_cpu"] > 0
    assert report["onnx.cos_min"] >= 0.995
