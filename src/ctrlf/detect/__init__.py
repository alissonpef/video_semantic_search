"""Fábrica do detector conforme o modo fake/perfil."""

from __future__ import annotations

from ctrlf.config import Settings
from ctrlf.detect.base import Detector
from ctrlf.detect.fake import FakeDetector


def get_detector(settings: Settings) -> Detector:
    if settings.fake_models:
        return FakeDetector()
    from ctrlf.detect.rfdetr_detector import (  # noqa: PLC0415
        RFDETRDetector,
    )  # import tardio: torch/rfdetr são pesados

    return RFDETRDetector(settings)
