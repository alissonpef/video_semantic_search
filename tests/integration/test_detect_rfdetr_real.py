"""RF-DETR Nano real em CPU numa imagem sintética (baixa os pesos na 1ª execução)."""

from __future__ import annotations

import numpy as np
import pytest
from rfdetr.assets.coco_classes import COCO_CLASSES

from ctrlf.config import Settings
from ctrlf.detect.base import Detection
from ctrlf.detect.rfdetr_detector import RFDETRDetector

pytestmark = [pytest.mark.slow, pytest.mark.needs_network]


def synthetic_frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), 90, dtype=np.uint8)
    img[300:, :] = (40, 120, 60)  # "chão"
    img[180:320, 220:420] = (30, 30, 200)  # bloco vermelho (BGR)
    img[330:380, 240:300] = 20
    img[330:380, 340:400] = 20  # "rodas"
    return np.clip(img + rng.integers(0, 12, img.shape), 0, 255).astype(np.uint8)


def test_rfdetr_nano_real_cpu_returns_coco_detections(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(_env_file=None, data_dir=tmp_path, ctrlf_profile="cpu")
    det = RFDETRDetector(settings)
    assert det.device == "cpu"
    frame = synthetic_frame()
    try:
        (low,) = det.detect([frame], conf=0.01)  # limiar baixo: garante caixas para checar
        (high,) = det.detect([frame], conf=0.99)
    finally:
        det.unload()
    assert det._model is None
    assert low, "o RF-DETR deveria devolver ao menos uma caixa com conf >= 0.01"
    names = set(COCO_CLASSES.values())
    for d in low:
        assert isinstance(d, Detection) and d.cls in names
        assert 0.01 <= d.conf <= 1.0
        assert -1 <= d.x1 < d.x2 <= 641 and -1 <= d.y1 < d.y2 <= 481  # pixels do frame original
    assert all(d.conf >= 0.99 for d in high) and len(high) <= len(low)
