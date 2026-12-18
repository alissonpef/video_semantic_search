"""Contrato do detector de objetos (PRD 5.1/5.13). Implementações: fake, RF-DETR (torch/ONNX)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Caixa em pixels do frame de entrada (x1, y1, x2, y2); ``cls`` é o nome COCO em inglês."""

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
        """Uma lista de detecções por frame (BGR, ``uint8``, HxWx3), só com ``conf >= conf``."""
        ...

    def unload(self) -> None: ...
