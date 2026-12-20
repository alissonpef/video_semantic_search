"""Métricas (PRD 6.2): acerto com tolerância, Recall@K, MRR@10, IoU temporal/R1@IoU, ECE e WER.

Funções puras."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ctrlf.eval.golden import GoldenQuery, Interval

TOLERANCE_S = 2.0
KS = (1, 5, 10)
MRR_CUTOFF = 10


@dataclass(frozen=True)
class RankedHit:
    video_key: str  # chave do manifesto (não o video_id interno)
    t_best: float


def is_hit(hit: RankedHit, relevant: Iterable[Interval], tol: float = TOLERANCE_S) -> bool:
    """``r.start - tol ≤ t_best ≤ r.end + tol`` para algum intervalo do mesmo vídeo."""
    return any(
        r.video_key == hit.video_key and r.start - tol <= hit.t_best <= r.end + tol
        for r in relevant
    )


def first_hit_rank(hits: Sequence[RankedHit], relevant: Sequence[Interval]) -> int | None:
    """Posição (base 1) do primeiro acerto, ou ``None``."""
    for rank, hit in enumerate(hits, start=1):
        if is_hit(hit, relevant):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr_at_k(ranks: Sequence[int | None], k: int = MRR_CUTOFF) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None and r <= k) / len(ranks)


def summarize(ranks: Sequence[int | None]) -> dict[str, float]:
    out: dict[str, float] = {f"recall@{k}": round(recall_at_k(ranks, k), 4) for k in KS}
    out["mrr@10"] = round(mrr_at_k(ranks), 4)
    out["n"] = float(len(ranks))
    return out


@dataclass
class QueryResult:
    query: GoldenQuery
    rank: int | None
    hits: list[RankedHit] = field(default_factory=list)


def evaluate(
    queries: Sequence[GoldenQuery],
    search: Callable[[GoldenQuery], Sequence[RankedHit]],
) -> list[QueryResult]:
    results = []
    for q in queries:
        hits = list(search(q))[:MRR_CUTOFF]
        results.append(QueryResult(q, first_hit_rank(hits, q.relevant), hits))
    return results


def aggregate(results: Sequence[QueryResult]) -> dict[str, dict[str, float]]:
    """Resumo geral e por ``type`` / ``lang`` (chaves ``all``, ``type:visual``, ``lang:pt``)."""
    groups: dict[str, list[int | None]] = defaultdict(list)
    for r in results:
        for key in ("all", f"type:{r.query.type}", f"lang:{r.query.lang}"):
            groups[key].append(r.rank)
    return {key: summarize(ranks) for key, ranks in sorted(groups.items())}


def parallel_pairs(queries: Sequence[GoldenQuery]) -> list[tuple[GoldenQuery, GoldenQuery]]:
    """Pares PT/EN visuais com o mesmo ground truth (E3)."""
    by_gt: dict[tuple[tuple[str, float, float], ...], dict[str, GoldenQuery]] = defaultdict(dict)
    for q in queries:
        if q.type != "visual":
            continue
        gt = tuple(sorted((r.video_key, r.start, r.end) for r in q.relevant))
        by_gt[gt].setdefault(q.lang, q)
    return [(g["pt"], g["en"]) for g in by_gt.values() if "pt" in g and "en" in g]


def percentile(values: Sequence[float], p: float) -> float:
    """Percentil por interpolação linear (p em 0..100)."""
    if not values:
        raise ValueError("sem valores")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """IoU temporal de dois intervalos ``(início, fim)`` em segundos (0 se disjuntos/vazios)."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 and inter > 0 else 0.0


def r1_at_iou(
    predictions: Sequence[tuple[float, float]],
    ground_truth: Sequence[Sequence[tuple[float, float]]],
    theta: float,
) -> float:
    """R1@IoU=θ (PRD 6.2): fração de queries cuja janela top-1 tem IoU ≥ θ com alguma GT."""
    if len(predictions) != len(ground_truth):
        raise ValueError("predictions e ground_truth devem ter o mesmo tamanho")
    if not predictions:
        return 0.0
    ok = sum(
        1
        for pred, gts in zip(predictions, ground_truth, strict=True)
        if any(temporal_iou(pred, gt) >= theta for gt in gts)
    )
    return ok / len(predictions)


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    """ECE com ``n_bins`` bins iguais em [0, 1] (PRD 6.2): Σ |B|/N · |acc(B) - conf(B)|.

    O bin ``i`` cobre ``(i/n, (i+1)/n]``; confiança 0 cai no primeiro bin.
    """
    if len(confidences) != len(correct):
        raise ValueError("confidences e correct devem ter o mesmo tamanho")
    if not confidences:
        return 0.0
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for conf, ok in zip(confidences, correct, strict=True):
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confiança fora de [0, 1]: {conf}")
        bins[max(math.ceil(conf * n_bins) - 1, 0)].append((conf, ok))
    total = len(confidences)
    ece = 0.0
    for members in bins.values():
        acc = sum(1 for _, ok in members if ok) / len(members)
        mean_conf = sum(c for c, _ in members) / len(members)
        ece += len(members) / total * abs(acc - mean_conf)
    return ece


_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_transcript(text: str) -> str:
    """Normalização do WER (PRD 6.2): minúsculas, sem pontuação, espaços colapsados."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER via ``jiwer.wer`` sobre os textos normalizados."""
    import jiwer  # noqa: PLC0415

    ref, hyp = normalize_transcript(reference), normalize_transcript(hypothesis)
    if not ref:
        raise ValueError("referência vazia após normalização")
    return float(jiwer.wer(ref, hyp))


def table(rows: Mapping[str, Mapping[str, float]]) -> str:
    """Tabela de texto alinhada (``nome  R@1  R@5  R@10  MRR@10  n``)."""
    header = f"{'':<14}{'R@1':>7}{'R@5':>7}{'R@10':>7}{'MRR@10':>8}{'n':>5}"
    lines = [header]
    for name, m in rows.items():
        lines.append(
            f"{name:<14}{m['recall@1']:>7.3f}{m['recall@5']:>7.3f}{m['recall@10']:>7.3f}"
            f"{m['mrr@10']:>8.3f}{int(m['n']):>5}"
        )
    return "\n".join(lines)
