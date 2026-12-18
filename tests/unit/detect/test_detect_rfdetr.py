"""Adaptador do RF-DETR sem baixar o modelo: nomes COCO, BGR→RGB, lotes, dispositivo e unload."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import supervision as sv
import torch

from ctrlf.config import Settings
from ctrlf.detect import get_detector
from ctrlf.detect.fake import FakeDetector
from ctrlf.detect.rfdetr_detector import (
    RFDETRDetector,
    class_names_of,
    resolve_device,
    to_detections,
)


def dets(class_ids: list[int], names: list[str] | None = None) -> sv.Detections:
    n = len(class_ids)
    out = sv.Detections(
        xyxy=np.array([[10, 20, 50, 80]] * n, dtype=np.float32).reshape(n, 4),
        confidence=np.linspace(0.9, 0.5, n).astype(np.float32),
        class_id=np.array(class_ids, dtype=int),
    )
    if names is not None:
        out.data["class_name"] = np.array(names)
    return out


def test_class_name_comes_from_rfdetr_data() -> None:
    assert class_names_of(dets([3, 1], ["car", "person"])) == ["car", "person"]


def test_coco_ids_are_one_indexed_and_sparse_in_fallback() -> None:
    # Checkpoint COCO: class_id é o id de categoria COCO (1 = person, 3 = car, 90 = toothbrush),
    # não a posição na lista de 80 nomes (onde 1 seria "bicycle").
    assert class_names_of(dets([1, 3, 90])) == ["person", "car", "toothbrush"]


def test_to_detections_keeps_pixels_and_confidence() -> None:
    (d,) = to_detections(dets([3], ["car"]))
    assert (d.x1, d.y1, d.x2, d.y2, d.cls) == (10, 20, 50, 80, "car")
    assert d.conf == pytest.approx(0.9)
    assert to_detections(sv.Detections.empty()) == []


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float, bool]] = []
        self.first_pixel: list[int] = []

    def predict(
        self, images: list[np.ndarray], threshold: float, include_source_image: bool
    ) -> Any:
        self.calls.append((len(images), threshold, include_source_image))
        self.first_pixel.extend(int(img[0, 0, 0]) for img in images)
        return [dets([1], ["person"]) for _ in images]


def test_detect_converts_bgr_to_rgb_in_batches(settings: Settings) -> None:
    det = RFDETRDetector(settings, device="cpu", batch_size=2)
    det._model = FakeModel()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[..., 0] = 255  # azul em BGR
    out = det.detect([frame] * 5, conf=0.4)
    assert [len(x) for x in out] == [1] * 5 and out[0][0].cls == "person"
    assert det._model.calls == [(2, 0.4, False), (2, 0.4, False), (1, 0.4, False)]
    assert det._model.first_pixel == [0] * 5  # canal 0 do RGB é o vermelho (zero)
    det.unload()
    assert det._model is None
    assert det.detect([], conf=0.4) == []


def test_device_follows_profile() -> None:
    assert resolve_device("cpu") == "cpu"

    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("gpu") == expected == resolve_device("gpu-small")


def test_factory_uses_fake_in_fake_mode_and_rfdetr_otherwise(settings: Settings) -> None:
    assert isinstance(get_detector(settings), FakeDetector)
    real = get_detector(settings.model_copy(update={"ctrlf_fake_models": False}))
    assert isinstance(real, RFDETRDetector) and real._model is None  # carga preguiçosa
