"""Deterministic 50/50 tune/test split for the golden set (E8, A2.7).

Within each ``type`` (visual/speech/mixed), queries are sorted by ``sha256(SALT + qid)``; the first
half (rounded down) goes to ``tune`` and the rest to ``test``. The result does not depend on file
order or environment.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from ctrlf.eval.golden import GoldenQuery

Split = Literal["all", "tune", "test"]
SPLITS: tuple[Split, ...] = ("all", "tune", "test")
SALT = "ctrlf-split-v1:"


def split_key(qid: str) -> str:
    return hashlib.sha256((SALT + qid).encode("utf-8")).hexdigest()


def assign_splits(queries: Sequence[GoldenQuery]) -> dict[str, Literal["tune", "test"]]:
    """``qid -> "tune" | "test"`` stratified by ``type``."""
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in queries:
        by_type[q.type].append(q.qid)
    out: dict[str, Literal["tune", "test"]] = {}
    for qids in by_type.values():
        ordered = sorted(qids, key=split_key)
        half = len(ordered) // 2
        for i, qid in enumerate(ordered):
            out[qid] = "tune" if i < half else "test"
    return out


def select_split(queries: Sequence[GoldenQuery], split: Split) -> list[GoldenQuery]:
    """Filter while preserving original order."""
    if split == "all":
        return list(queries)
    if split not in SPLITS:
        raise ValueError(f"invalid split: {split!r}")
    assigned = assign_splits(queries)
    return [q for q in queries if assigned[q.qid] == split]
