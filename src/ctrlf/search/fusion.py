"""Weighted RRF fusion over time buckets + temporal NMS (PRD 5.11). Pure functions."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

K = TypeVar("K", bound=Hashable)

Bucket = tuple[str, int]  # (video_id, ⌊t / W⌋)


def bucket_of(video_id: str, t: float, width_s: float) -> Bucket:
    return (video_id, math.floor(t / width_s))


def dense_ranks[K: Hashable](ordered_keys: Sequence[K]) -> dict[K, int]:
    """Dense rank (1, 2, 3...) by first occurrence: a bucket's rank is that of its best item."""
    ranks: dict[K, int] = {}
    for key in ordered_keys:
        if key not in ranks:
            ranks[key] = len(ranks) + 1
    return ranks


def rrf_fuse[K: Hashable](
    rankings: Mapping[str, Sequence[K]], weights: Mapping[str, float], k: int = 60
) -> list[tuple[K, float]]:
    """``score(b) = Σ_m w_m / (k + rank_m(b))``; missing buckets contribute 0.

    Returns ``(bucket, score)`` ordered by descending score; ties preserve the order in which the
    bucket first appeared (modalities in ``rankings`` iteration order).
    """
    scores: dict[K, float] = {}
    for modality, ordered in rankings.items():
        weight = weights[modality]
        for key, rank in dense_ranks(ordered).items():
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class Candidate:
    """A fused bucket, prior to post-processing."""

    bucket: Bucket
    score: float
    t_best: float
    modalities: list[str] = field(default_factory=list)
    debug: dict[str, float | int] = field(default_factory=dict)

    @property
    def video_id(self) -> str:
        return self.bucket[0]


def temporal_nms(candidates: Sequence[Candidate], min_gap_s: float) -> list[Candidate]:
    """In descending score order, drop same-video buckets within ``min_gap_s`` of a kept one."""
    kept: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: -c.score):
        if all(
            c.video_id != cand.video_id or abs(c.t_best - cand.t_best) >= min_gap_s for c in kept
        ):
            kept.append(cand)
    return kept


def window_around(
    t_best: float, scene: tuple[float, float] | None, half_width_s: float = 15.0
) -> tuple[float, float]:
    """Scene containing ``t_best`` ∩ ``[t_best - 15, t_best + 15]``; no scene → just the window."""
    lo, hi = max(t_best - half_width_s, 0.0), t_best + half_width_s
    if scene is not None:
        lo, hi = max(lo, scene[0]), min(hi, scene[1])
    return (lo, hi) if hi > lo else (t_best, t_best)
