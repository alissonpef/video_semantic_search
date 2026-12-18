"""SigLIP 2 / e5 reais (marcador slow): sanidade semântica do wrapper com modelos do HF."""

from __future__ import annotations

import numpy as np
import pytest

from ctrlf.config import Settings
from ctrlf.embed import get_image_embedder, get_speech_embedder, get_visual_text_embedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real() -> Settings:
    return Settings(_env_file=None, ctrlf_fake_models=False)


def solid(rgb: tuple[int, int, int]) -> np.ndarray:
    return np.full((240, 320, 3), rgb, dtype=np.uint8)


def test_siglip_wrapper_outputs_and_color_semantics(real: Settings) -> None:
    img = get_image_embedder(real)
    txt = get_visual_text_embedder(real)
    frames = img.embed_images([solid((220, 0, 0)), solid((0, 0, 220)), solid((0, 180, 0))])
    queries = txt.embed_text(["a solid red image", "a solid blue image", "a solid green image"])
    assert frames.shape == (3, 768) and queries.shape == (3, 768)
    assert np.linalg.norm(frames, axis=1) == pytest.approx([1, 1, 1], abs=1e-4)
    sims = queries @ frames.T  # linha = query, coluna = frame
    assert list(np.argmax(sims, axis=1)) == [0, 1, 2]


def test_siglip_handles_portuguese_and_uppercase(real: Settings) -> None:
    txt = get_visual_text_embedder(real)
    a, b = txt.embed_text(["Imagem VERMELHA"]), txt.embed_text(["imagem vermelha"])
    assert float(a[0] @ b[0]) == pytest.approx(1.0, abs=1e-4)  # lowercase aplicado


def test_e5_prefixes_and_paraphrase_ranking(real: Settings) -> None:
    e5 = get_speech_embedder(real)
    passages = e5.embed_passages(
        [
            "O gradiente descendente atualiza os pesos pela taxa de aprendizado.",
            "A receita leva dois ovos.",
        ]
    )
    q = e5.embed_queries(["como funciona o learning rate"])[0]
    assert passages.shape == (2, 384) and (passages @ q)[0] > (passages @ q)[1]
