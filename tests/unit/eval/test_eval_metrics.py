from __future__ import annotations

import pytest

from ctrlf.eval.golden import GoldenQuery, Interval
from ctrlf.eval.metrics import (
    RankedHit,
    aggregate,
    evaluate,
    first_hit_rank,
    is_hit,
    mrr_at_k,
    parallel_pairs,
    percentile,
    recall_at_k,
    summarize,
    table,
)


def iv(video: str, start: float, end: float) -> Interval:
    return Interval(video_key=video, start=start, end=end)


@pytest.mark.parametrize(
    ("t", "expected"),
    [(7.99, False), (8.0, True), (10.0, True), (15.0, True), (17.0, True), (17.01, False)],
)
def test_is_hit_uses_two_second_tolerance_on_both_sides(t: float, expected: bool) -> None:
    assert is_hit(RankedHit("a", t), [iv("a", 10.0, 15.0)]) is expected


def test_is_hit_requires_same_video_and_any_interval() -> None:
    rel = [iv("a", 0, 1), iv("b", 50, 60)]
    assert not is_hit(RankedHit("c", 0.5), rel)
    assert not is_hit(RankedHit("a", 55), rel)
    assert is_hit(RankedHit("b", 55), rel)


def test_first_hit_rank_is_one_based() -> None:
    hits = [RankedHit("a", 100), RankedHit("a", 50), RankedHit("a", 10)]
    assert first_hit_rank(hits, [iv("a", 9, 11)]) == 3
    assert first_hit_rank(hits, [iv("b", 9, 11)]) is None


def test_recall_and_mrr_reference_values() -> None:
    ranks = [1, 3, None, 12, 6]
    assert recall_at_k(ranks, 1) == pytest.approx(1 / 5)
    assert recall_at_k(ranks, 5) == pytest.approx(2 / 5)
    assert recall_at_k(ranks, 10) == pytest.approx(3 / 5)  # o rank 6 entra, o 12 não
    # rank 12 fica fora do corte de 10; rank 6 conta
    assert mrr_at_k(ranks) == pytest.approx((1 + 1 / 3 + 1 / 6) / 5)
    assert recall_at_k([], 5) == 0.0 and mrr_at_k([]) == 0.0


def test_summarize_rounds_and_counts() -> None:
    s = summarize([1, None])
    assert s == {"recall@1": 0.5, "recall@5": 0.5, "recall@10": 0.5, "mrr@10": 0.5, "n": 2.0}


def query(qid: str, lang: str, type_: str, rel: list[Interval]) -> GoldenQuery:
    return GoldenQuery(qid=qid, query=qid, lang=lang, type=type_, relevant=rel)  # type: ignore[arg-type]


def test_evaluate_and_aggregate_by_type_and_lang() -> None:
    qs = [
        query("q1", "pt", "visual", [iv("a", 0, 4)]),
        query("q2", "en", "visual", [iv("a", 0, 4)]),
        query("q3", "pt", "speech", [iv("a", 8, 12)]),
    ]
    ranking = {
        "q1": [RankedHit("a", 1)],
        "q2": [RankedHit("a", 30), RankedHit("a", 2)],
        "q3": [RankedHit("a", 30)],
    }
    results = evaluate(qs, lambda q: ranking[q.qid])
    assert [r.rank for r in results] == [1, 2, None]
    agg = aggregate(results)
    assert set(agg) == {"all", "lang:en", "lang:pt", "type:speech", "type:visual"}
    assert agg["all"]["recall@1"] == pytest.approx(1 / 3, abs=1e-4)
    assert agg["type:visual"]["mrr@10"] == pytest.approx(0.75)
    assert agg["type:speech"]["recall@10"] == 0.0 and agg["lang:pt"]["n"] == 2.0


def test_evaluate_truncates_to_top_10() -> None:
    q = query("q", "pt", "visual", [iv("a", 100, 101)])
    hits = [RankedHit("a", float(i)) for i in range(12)] + [RankedHit("a", 100)]
    assert evaluate([q], lambda _q: hits)[0].rank is None


def test_parallel_pairs_match_on_identical_ground_truth() -> None:
    gt = [iv("a", 0, 4)]
    qs = [
        query("pt1", "pt", "visual", gt),
        query("en1", "en", "visual", gt),
        query("pt2", "pt", "visual", [iv("a", 4, 8)]),  # sem par
        query("pt3", "pt", "speech", gt),  # não visual
        query("en3", "en", "visual", [iv("b", 0, 4)]),  # outro GT
    ]
    assert [(p.qid, e.qid) for p, e in parallel_pairs(qs)] == [("pt1", "en1")]


def test_percentile_linear_interpolation() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0) == 10 and percentile(values, 100) == 40
    assert percentile(values, 50) == pytest.approx(25.0)
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_table_renders_every_row() -> None:
    text = table({"hybrid": summarize([1, 2, None])})
    assert "R@5" in text and "hybrid" in text and "0.500" in text
