"""E8: grade de pesos RRF, escolha no tune e regra de atualização no test (Δ MRR ≥ 0,02)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from ctrlf.config import Settings
from ctrlf.eval.experiments.e8_weights import (
    MIN_TEST_MRR_GAIN,
    default_weights,
    evaluator_from_searcher,
    recommendation,
    run_e8,
    run_grid,
    weight_grid,
)
from ctrlf.eval.golden import GoldenQuery, Interval
from ctrlf.eval.metrics import RankedHit


def gq(qid: str) -> GoldenQuery:
    return GoldenQuery(
        qid=qid,
        query=qid,
        lang="pt",
        type="mixed",
        relevant=[Interval(video_key="v", start=10, end=12)],
    )


TUNE = [gq(f"t{i}") for i in range(4)]
TEST = [gq(f"x{i}") for i in range(4)]


def fixed_mrr(table: Mapping[tuple[float, float, float], float]):  # type: ignore[no-untyped-def]
    """Avaliador sintético: MRR dado por (split, pesos)."""

    def run(queries: Sequence[GoldenQuery], w: Mapping[str, float]) -> dict[str, float]:
        key = (w["visual"], w["speech_sem"], w["speech_bm25"])
        split = "tune" if queries[0].qid.startswith("t") else "test"
        mrr = table.get(key, 0.30) + (0.0 if split == "tune" else table.get(("test", *key), 0.0))  # type: ignore[arg-type]
        return {"recall@1": mrr, "recall@5": mrr, "recall@10": mrr, "mrr@10": mrr, "n": 4.0}

    return run


def test_grid_has_27_combinations_from_prd_table() -> None:
    grid = weight_grid()
    assert len(grid) == 27 and len({tuple(w.values()) for w in grid}) == 27
    assert {w["visual"] for w in grid} == {0.5, 1.0, 1.5}
    assert {w["speech_sem"] for w in grid} == {0.5, 1.0, 1.5}
    assert {w["speech_bm25"] for w in grid} == {0.3, 0.7, 1.0}


def test_default_weights_match_settings() -> None:
    s = Settings(_env_file=None)
    assert default_weights() == {
        "visual": s.fusion_w_visual,
        "speech_sem": s.fusion_w_speech_sem,
        "speech_bm25": s.fusion_w_speech_bm25,
    }
    assert default_weights() in weight_grid()


def test_e8_recommends_update_when_test_gain_reaches_threshold() -> None:
    # (1.5, 0.5, 0.3) é o melhor no tune e ganha +0.03 no test
    ev = fixed_mrr({(1.5, 0.5, 0.3): 0.60, (1.0, 1.0, 0.7): 0.50, ("test", 1.5, 0.5, 0.3): -0.07})
    out = run_grid(TUNE, TEST, ev)
    assert out.best == {"visual": 1.5, "speech_sem": 0.5, "speech_bm25": 0.3}
    assert out.test_best["mrr@10"] == pytest.approx(0.53)
    assert out.test_default["mrr@10"] == pytest.approx(0.50)
    assert out.delta_test_mrr == pytest.approx(0.03) and out.update_defaults
    text = recommendation(out)
    assert "update defaults" in text and "FUSION_W_VISUAL=1.5" in text
    assert "FUSION_W_SPEECH_BM25=0.3" in text


def test_e8_keeps_defaults_when_gain_below_threshold() -> None:
    ev = fixed_mrr({(1.5, 0.5, 0.3): 0.60, (1.0, 1.0, 0.7): 0.50, ("test", 1.5, 0.5, 0.3): -0.09})
    out = run_grid(TUNE, TEST, ev)
    assert out.delta_test_mrr == pytest.approx(0.01)
    assert out.delta_test_mrr < MIN_TEST_MRR_GAIN
    assert not out.update_defaults and "keep current defaults" in recommendation(out)


def test_e8_gain_exactly_at_threshold_updates() -> None:
    ev = fixed_mrr({(1.5, 0.5, 0.3): 0.60, (1.0, 1.0, 0.7): 0.50, ("test", 1.5, 0.5, 0.3): -0.08})
    out = run_grid(TUNE, TEST, ev)
    assert out.delta_test_mrr == pytest.approx(MIN_TEST_MRR_GAIN) and out.update_defaults


def test_e8_best_equal_to_default_never_recommends_change() -> None:
    out = run_grid(TUNE, TEST, fixed_mrr({(1.0, 1.0, 0.7): 0.9}))
    assert out.best == out.default and out.delta_test_mrr == 0.0 and not out.update_defaults


def test_e8_tie_break_is_first_in_grid_order() -> None:
    out = run_grid(TUNE, TEST, fixed_mrr({}))  # todos empatados em 0.30
    assert out.best == weight_grid()[0]


def test_run_e8_end_to_end_with_searcher() -> None:
    """Busca sintética: o hit certo sobe para o topo quando w_vis domina."""
    queries = [gq(f"q{i}") for i in range(8)]

    def make_searcher(w: Mapping[str, float]):  # type: ignore[no-untyped-def]
        def search(_q: GoldenQuery) -> list[RankedHit]:
            good, bad = RankedHit("v", 11.0), RankedHit("v", 100.0)
            return [good, bad] if w["visual"] > w["speech_sem"] else [bad, good]

        return search

    result, outcome = run_e8(queries, evaluator_from_searcher(make_searcher))
    assert outcome.best["visual"] > outcome.best["speech_sem"]
    assert result.metrics["test_best"]["mrr@10"] == 1.0
    assert result.metrics["test_default"]["mrr@10"] == 0.5
    assert result.metrics["update_defaults"] is True
    assert result.params["n_tune"] + result.params["n_test"] == 8
    assert len(result.details["tune"]) == 27 and result.mlflow_experiment == "search-eval"
