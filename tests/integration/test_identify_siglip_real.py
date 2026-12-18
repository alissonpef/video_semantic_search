"""Zero-shot com o SigLIP 2 real (marcador slow) sobre uma imagem sintética."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ctrlf.config import Settings
from ctrlf.embed import get_visual_text_embedder
from ctrlf.vlm.zeroshot import VocabEntry, ZeroShotClassifier, resolve_logit_scale

pytestmark = pytest.mark.slow

VOCAB = [
    VocabEntry("placa de pare", "stop sign"),
    VocabEntry("banana", "banana"),
    VocabEntry("cachorro", "dog"),
    VocabEntry("xícara", "cup"),
    VocabEntry("teclado", "keyboard"),
]


def stop_sign() -> np.ndarray:
    """Octógono vermelho com borda branca e o texto STOP (RGB, 224x224)."""
    img = np.full((224, 224, 3), (200, 220, 235), dtype=np.uint8)
    angles = np.deg2rad(np.arange(8) * 45 + 22.5)
    pts = np.stack([112 + 95 * np.cos(angles), 112 + 95 * np.sin(angles)], axis=1).astype(np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))
    inner = np.stack([112 + 85 * np.cos(angles), 112 + 85 * np.sin(angles)], axis=1).astype(
        np.int32
    )
    cv2.fillPoly(img, [inner], (200, 16, 30))
    cv2.putText(img, "STOP", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (255, 255, 255), 6)
    return img


def test_siglip_zeroshot_on_synthetic_stop_sign(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, ctrlf_fake_models=False)
    embedder = get_visual_text_embedder(settings)
    scale = resolve_logit_scale(embedder)
    assert scale > 1.0  # exp(logit_scale) aprendido (não o padrão dos fakes)
    clf = ZeroShotClassifier(VOCAB, embedder, embedder, tmp_path)  # type: ignore[arg-type]
    cands = clf.classify(stop_sign(), top_k=5)
    assert cands[0].label_pt == "placa de pare", cands
    assert sum(c.prob for c in cands) == pytest.approx(1.0, abs=1e-4)
    assert clf.cache_path.exists()
