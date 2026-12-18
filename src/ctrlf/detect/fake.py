"""Detector fake determinístico (PRD 6.8): caixa fixa no centro, classe ``cup``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ctrlf.detect.base import Detection


class FakeDetector:
    name = "fake-detector"

    def __init__(self, cls: str = "cup", conf: float = 0.9) -> None:
        self.cls, self.conf = cls, conf

    def detect(self, frames_bgr: Sequence[np.ndarray], conf: float = 0.0) -> list[list[Detection]]:
        out: list[list[Detection]] = []
        for frame in frames_bgr:
            h, w = frame.shape[:2]
            box = Detection(w * 0.3, h * 0.3, w * 0.7, h * 0.7, self.cls, self.conf)
            out.append([box] if box.conf >= conf else [])
        return out

    def unload(self) -> None:
        return None
