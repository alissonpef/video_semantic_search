"""Object detector contract (PRD 5.1/5.13). Implementations: fake, RF-DETR (torch/ONNX)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Box in input-frame pixels (x1, y1, x2, y2); ``cls`` is the English COCO class name."""

    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    conf: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class Detector(Protocol):
    name: str

    def detect(self, frames_bgr: Sequence[np.ndarray], conf: float) -> list[list[Detection]]:
        """One list of detections per frame (BGR, ``uint8``, HxWx3), only with ``conf >= conf``."""
        ...

    def unload(self) -> None: ...
