"""Avaliação das fronteiras de capítulos (PRD 6.2): F1 com tolerância de ±5 s.

``configs/eval/golden/chapters_gt.jsonl`` — uma linha por vídeo anotado pelo usuário:
``{"video_key": "own_aula1", "boundaries": [62.0, 185.5]}`` (instantes internos, em segundos,
em que um capítulo termina e o próximo começa; sem 0 e sem a duração).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field, field_validator

from ctrlf.schemas.primitives import StrictModel

TOLERANCE_S = 5.0


class ChapterGT(StrictModel):
    video_key: str = Field(min_length=1)
    boundaries: list[float]
    note: str | None = None

    @field_validator("boundaries")
    @classmethod
    def _sorted_positive(cls, value: list[float]) -> list[float]:
        if any(t <= 0 for t in value):
            raise ValueError("fronteiras devem ser > 0 (o início do vídeo não é fronteira)")
        return sorted(value)


@dataclass(frozen=True)
class BoundaryScore:
    precision: float
    recall: float
    f1: float
    tp: int
    n_pred: int
    n_gt: int


def match_boundaries(
    pred: Sequence[float], gt: Sequence[float], tolerance: float = TOLERANCE_S
) -> int:
    """Pareamento um-para-um guloso pela menor distância (cada fronteira casa no máximo uma vez)."""
    pairs = sorted(
        (abs(p - g), i, j)
        for i, p in enumerate(pred)
        for j, g in enumerate(gt)
        if abs(p - g) <= tolerance + 1e-9
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    return len(used_p)


def boundary_f1(
    pred: Sequence[float], gt: Sequence[float], tolerance: float = TOLERANCE_S
) -> BoundaryScore:
    """Precisão, recall e F1 das fronteiras. Sem fronteiras nos dois lados ⇒ 1.0 (acerto)."""
    tp = match_boundaries(pred, gt, tolerance)
    if not pred and not gt:
        return BoundaryScore(1.0, 1.0, 1.0, 0, 0, 0)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gt) if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BoundaryScore(precision, recall, f1, tp, len(pred), len(gt))


def boundaries_from_chapters(chapters: Sequence[dict[str, float]]) -> list[float]:
    """Fronteiras previstas = ``t_start`` de cada capítulo exceto o primeiro."""
    starts = sorted(float(c["t_start"]) for c in chapters)
    return starts[1:]


def load_gt(path: Path) -> list[ChapterGT]:
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(ChapterGT.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{n}: {exc}") from exc
    return out


def aggregate(scores: Sequence[BoundaryScore]) -> dict[str, float]:
    """Média por vídeo (macro) e F1 micro (somando tp/pred/gt)."""
    if not scores:
        return {}
    tp = sum(s.tp for s in scores)
    n_pred = sum(s.n_pred for s in scores)
    n_gt = sum(s.n_gt for s in scores)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return {
        "f1_at_5s": round(sum(s.f1 for s in scores) / len(scores), 4),
        "precision_at_5s": round(sum(s.precision for s in scores) / len(scores), 4),
        "recall_at_5s": round(sum(s.recall for s in scores) / len(scores), 4),
        "f1_micro_at_5s": round(2 * p * r / (p + r) if p + r else 0.0, 4),
        "n_videos": len(scores),
        "n_chapters_mean": round(sum(s.n_pred + 1 for s in scores) / len(scores), 2),
    }
