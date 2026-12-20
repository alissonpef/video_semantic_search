"""Hybrid frame sampling (RF-08): scene midpoints U uniform grid + cosine deduplication."""

from __future__ import annotations

import bisect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ctrlf.video.scenes import SceneSpan

Source = Literal["uniform", "scene_key"]
END_MARGIN_S = 0.05  # avoid requesting a frame exactly at the end of the file


@dataclass(frozen=True)
class Sample:
    t_sec: float
    source: Source
    scene_idx: int


type Sampler = Callable[[list[SceneSpan], float, float], list[Sample]]


def select_timestamps(
    scenes: list[SceneSpan], duration_s: float, visual_fps: float
) -> list[Sample]:
    """Sorted union of keyframes (scene midpoints) and the ``k/visual_fps`` grid.

    Timestamps are rounded to milliseconds (``frame_id`` is derived from ``t_ms``); on collision
    the scene keyframe takes precedence.
    """
    if visual_fps <= 0:
        raise ValueError("visual_fps must be positive")
    if not scenes:
        raise ValueError("at least one scene is required")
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
    """Which frames to keep. Drops ``uniform`` frames whose cosine to the last kept > threshold.

    Scene keyframes are never dropped. ``embeddings`` must be L2-normalized and in temporal order.
    """
    if len(embeddings) != len(sources):
        raise ValueError("embeddings and sources must have the same length")
    keep: list[bool] = []
    last: np.ndarray | None = None
    for emb, source in zip(embeddings, sources, strict=True):
        if source == "scene_key" or last is None or float(emb @ last) <= threshold:
            keep.append(True)
            last = emb
        else:
            keep.append(False)
    return keep
