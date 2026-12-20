"""Detecção de cenas com PySceneDetect (``AdaptiveDetector``)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

MIN_SCENE_S = 0.05  # cenas menores que isso são fundidas à vizinha


@dataclass(frozen=True)
class SceneSpan:
    idx: int
    t_start: float
    t_end: float

    @property
    def t_mid(self) -> float:
        return (self.t_start + self.t_end) / 2


def normalize_scenes(cuts: list[tuple[float, float]], duration_s: float) -> list[SceneSpan]:
    """Garante cenas contíguas cobrindo ``[0, duration_s]``; sem cortes → uma cena."""
    if duration_s <= 0:
        raise ValueError("duration_s deve ser positivo")
    boundaries = sorted({round(start, 3) for start, _ in cuts if 0 < start < duration_s})
    points = [0.0, *boundaries, round(duration_s, 3)]
    spans: list[tuple[float, float]] = []
    for start, end in itertools.pairwise(points):
        if spans and end - start < MIN_SCENE_S:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return [SceneSpan(i, s, e) for i, (s, e) in enumerate(spans)]


def detect_scenes(path: Path | str, duration_s: float) -> list[SceneSpan]:
    """Executa o ``AdaptiveDetector``; sem cortes, o vídeo inteiro é uma cena."""
    from scenedetect import AdaptiveDetector, detect  # noqa: PLC0415

    found = detect(str(path), AdaptiveDetector())
    cuts = [(a.seconds, b.seconds) for a, b in found]
    return normalize_scenes(cuts, duration_s)
