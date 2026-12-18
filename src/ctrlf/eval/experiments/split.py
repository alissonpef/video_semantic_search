"""Split 50/50 determinístico tune/test do golden set (E8, A2.7).

Dentro de cada ``type`` (visual/speech/mixed), as queries são ordenadas por
``sha256(SALT + qid)`` e a primeira metade (arredondada para baixo) vai para ``tune``; o resto
para ``test``. O resultado não depende da ordem do arquivo nem do ambiente.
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
    """``qid -> "tune" | "test"`` estratificado por ``type``."""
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
    """Filtra preservando a ordem original."""
    if split == "all":
        return list(queries)
    if split not in SPLITS:
        raise ValueError(f"split inválido: {split!r}")
    assigned = assign_splits(queries)
    return [q for q in queries if assigned[q.qid] == split]
