"""Amostragem híbrida de frames (RF-08): meio de cada cena U grade uniforme + dedup por cosseno."""

from __future__ import annotations

import bisect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ctrlf.video.scenes import SceneSpan

Source = Literal["uniform", "scene_key"]
END_MARGIN_S = 0.05  # evita pedir o frame exatamente no fim do arquivo


@dataclass(frozen=True)
class Sample:
    t_sec: float
    source: Source
    scene_idx: int


type Sampler = Callable[[list[SceneSpan], float, float], list[Sample]]


def select_timestamps(
    scenes: list[SceneSpan], duration_s: float, visual_fps: float
) -> list[Sample]:
    """União ordenada de keyframes (meio de cada cena) e grade ``k/visual_fps``.

    Timestamps são arredondados ao milissegundo (o ``frame_id`` é derivado de ``t_ms``); em colisão
    o keyframe de cena prevalece.
    """
    if visual_fps <= 0:
        raise ValueError("visual_fps deve ser positivo")
    if not scenes:
        raise ValueError("é preciso ao menos uma cena")
    limit = max(duration_s - END_MARGIN_S, 0.0)
    starts = [s.t_start for s in scenes]

    def scene_of(t: float) -> int:
        return scenes[max(bisect.bisect_right(starts, t) - 1, 0)].idx

    by_ms: dict[int, Sample] = {}
    step = 1.0 / visual_fps
    k = 0
    while (t := round(k * step, 3)) <= limit:
        by_ms[round(t * 1000)] = Sample(t, "uniform", scene_of(t))
        k += 1
    for scene in scenes:
        t = round(min(scene.t_mid, limit), 3)
        by_ms[round(t * 1000)] = Sample(t, "scene_key", scene.idx)
    return [by_ms[ms] for ms in sorted(by_ms)]


def dedup_mask(embeddings: np.ndarray, sources: list[Source], threshold: float) -> list[bool]:
    """Quais frames manter. Descarta o ``uniform`` cujo cosseno com o último mantido > threshold.

    Keyframes de cena nunca são descartados. ``embeddings`` deve estar L2-normalizado e em ordem
    temporal.
    """
    if len(embeddings) != len(sources):
        raise ValueError("embeddings e sources devem ter o mesmo tamanho")
    keep: list[bool] = []
    last: np.ndarray | None = None
    for emb, source in zip(embeddings, sources, strict=True):
        if source == "scene_key" or last is None or float(emb @ last) <= threshold:
            keep.append(True)
            last = emb
        else:
            keep.append(False)
    return keep
