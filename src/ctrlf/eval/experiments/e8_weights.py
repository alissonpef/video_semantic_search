"""E8 (PRD 6.3, item 2.8): grade de pesos RRF ajustada no split ``tune`` e julgada no ``test``.

Regra: recomendar novos defaults só se o MRR@10 no split de teste melhorar ≥ 0,02 em relação aos
pesos atuais. O experimento só IMPRIME a recomendação; os ``Settings`` não são alterados.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ctrlf.config import Settings
from ctrlf.eval.experiments.harness import ExperimentResult
from ctrlf.eval.experiments.split import select_split
from ctrlf.eval.golden import GoldenQuery
from ctrlf.eval.metrics import evaluate, summarize

GRID_VISUAL = (0.5, 1.0, 1.5)
GRID_SPEECH_SEM = (0.5, 1.0, 1.5)
GRID_SPEECH_BM25 = (0.3, 0.7, 1.0)
MIN_TEST_MRR_GAIN = 0.02
ENV_NAMES = {
    "visual": "FUSION_W_VISUAL",
    "speech_sem": "FUSION_W_SPEECH_SEM",
    "speech_bm25": "FUSION_W_SPEECH_BM25",
}

Weights = dict[str, float]
# (queries, pesos) -> summarize(...) (recall@K, mrr@10, n)
WeightsEvaluator = Callable[[Sequence[GoldenQuery], Mapping[str, float]], dict[str, float]]


def weight_grid() -> list[Weights]:
    """As 27 combinações da tabela 6.3, em ordem determinística."""
    return [
        {"visual": v, "speech_sem": s, "speech_bm25": b}
        for v, s, b in itertools.product(GRID_VISUAL, GRID_SPEECH_SEM, GRID_SPEECH_BM25)
    ]


def default_weights() -> Weights:
    """Defaults declarados nos ``Settings`` (sem ler .env: é o valor do código)."""
    fields = Settings.model_fields
    return {
        "visual": float(fields["fusion_w_visual"].default),
        "speech_sem": float(fields["fusion_w_speech_sem"].default),
        "speech_bm25": float(fields["fusion_w_speech_bm25"].default),
    }


def weights_label(w: Mapping[str, float]) -> str:
    return f"vis={w['visual']:g},sem={w['speech_sem']:g},bm25={w['speech_bm25']:g}"


def evaluator_from_searcher(
    make_searcher: Callable[[Mapping[str, float]], Callable[[GoldenQuery], Any]],
) -> WeightsEvaluator:
    """Adapta uma fábrica ``pesos -> busca`` (HTTP ou em processo) para ``WeightsEvaluator``."""

    def run(queries: Sequence[GoldenQuery], weights: Mapping[str, float]) -> dict[str, float]:
        return summarize([r.rank for r in evaluate(queries, make_searcher(weights))])

    return run


@dataclass
class E8Outcome:
    tune: list[tuple[Weights, dict[str, float]]] = field(default_factory=list)
    best: Weights = field(default_factory=dict)
    default: Weights = field(default_factory=dict)
    test_best: dict[str, float] = field(default_factory=dict)
    test_default: dict[str, float] = field(default_factory=dict)

    @property
    def delta_test_mrr(self) -> float:
        return round(self.test_best["mrr@10"] - self.test_default["mrr@10"], 4)

    @property
    def update_defaults(self) -> bool:
        return self.best != self.default and self.delta_test_mrr >= MIN_TEST_MRR_GAIN - 1e-9


def run_grid(
    tune_queries: Sequence[GoldenQuery],
    test_queries: Sequence[GoldenQuery],
    evaluate_weights: WeightsEvaluator,
    *,
    grid: Sequence[Weights] | None = None,
    default: Weights | None = None,
) -> E8Outcome:
    """Escolhe no ``tune`` (MRR@10, depois R@5, depois ordem da grade) e mede no ``test``."""
    if not tune_queries or not test_queries:
        raise ValueError("os splits tune e test precisam de queries")
    grid = list(grid or weight_grid())
    default = dict(default or default_weights())
    out = E8Outcome(default=default)
    for w in grid:
        out.tune.append((dict(w), evaluate_weights(tune_queries, w)))
    best_idx = max(
        range(len(out.tune)),
        key=lambda i: (out.tune[i][1]["mrr@10"], out.tune[i][1]["recall@5"], -i),
    )
    out.best = out.tune[best_idx][0]
    out.test_default = evaluate_weights(test_queries, default)
    out.test_best = (
        out.test_default if out.best == default else evaluate_weights(test_queries, out.best)
    )
    return out


def recommendation(outcome: E8Outcome) -> str:
    """Texto impresso ao fim do E8 (não altera nenhum arquivo)."""
    head = (
        f"E8: melhor no tune = {weights_label(outcome.best)}; MRR@10 no test: "
        f"{outcome.test_best['mrr@10']:.4f} vs default {weights_label(outcome.default)} "
        f"{outcome.test_default['mrr@10']:.4f} (Δ = {outcome.delta_test_mrr:+.4f}; "
        f"regra: Δ ≥ {MIN_TEST_MRR_GAIN})"
    )
    if not outcome.update_defaults:
        return head + "\nRECOMENDAÇÃO: manter os defaults atuais."
    env = "\n".join(f"  {ENV_NAMES[k]}={v:g}" for k, v in outcome.best.items())
    return (
        head + "\nRECOMENDAÇÃO: atualizar os defaults (config.py / .env.example / PRD 5.5) para:\n"
        f"{env}"
    )


def to_result(
    outcome: E8Outcome, n_tune: int, n_test: int, params: dict[str, Any]
) -> ExperimentResult:
    return ExperimentResult(
        name="e8",
        params={
            **params,
            "grid_visual": list(GRID_VISUAL),
            "grid_speech_sem": list(GRID_SPEECH_SEM),
            "grid_speech_bm25": list(GRID_SPEECH_BM25),
            "n_tune": n_tune,
            "n_test": n_test,
            "default": weights_label(outcome.default),
            "best": weights_label(outcome.best),
        },
        metrics={
            "test_best": outcome.test_best,
            "test_default": outcome.test_default,
            "delta_test_mrr@10": outcome.delta_test_mrr,
            "update_defaults": outcome.update_defaults,
        },
        details={
            "tune": [{"weights": w, **m} for w, m in outcome.tune],
            "best_weights": outcome.best,
            "default_weights": outcome.default,
            "recommendation": recommendation(outcome),
        },
    )


def run_e8(
    queries: Sequence[GoldenQuery],
    evaluate_weights: WeightsEvaluator,
    params: dict[str, Any] | None = None,
) -> tuple[ExperimentResult, E8Outcome]:
    tune, test = select_split(queries, "tune"), select_split(queries, "test")
    outcome = run_grid(tune, test, evaluate_weights)
    return to_result(outcome, len(tune), len(test), params or {}), outcome
