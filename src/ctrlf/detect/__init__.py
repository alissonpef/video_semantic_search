"""Detector factory based on fake mode / profile."""

from __future__ import annotations

from ctrlf.config import Settings
from ctrlf.detect.base import Detector
from ctrlf.detect.fake import FakeDetector


def get_detector(settings: Settings) -> Detector:
    if settings.fake_models:
        return FakeDetector()
    from ctrlf.detect.rfdetr_detector import (  # noqa: PLC0415
        RFDETRDetector,
    )  # lazy import: torch/rfdetr are heavy

    return RFDETRDetector(settings)
