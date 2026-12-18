"""Split 50/50 determinístico tune/test (E8, A2.7)."""

from __future__ import annotations

import random

import pytest

from ctrlf.eval.experiments.split import assign_splits, select_split, split_key
from ctrlf.eval.golden import GoldenQuery, Interval


def gq(qid: str, type_: str = "visual") -> GoldenQuery:
    return GoldenQuery(
        qid=qid,
        query=qid,
        lang="pt",
        type=type_,  # type: ignore[arg-type]
        relevant=[Interval(video_key="v", start=0, end=1)],
    )


QUERIES = (
    [gq(f"v{i:02d}", "visual") for i in range(30)]
    + [gq(f"s{i:02d}", "speech") for i in range(21)]
    + [gq(f"m{i:02d}", "mixed") for i in range(10)]
)


def test_split_is_half_per_type_and_disjoint() -> None:
    tune, test = select_split(QUERIES, "tune"), select_split(QUERIES, "test")
    assert {q.qid for q in tune}.isdisjoint({q.qid for q in test})
    assert len(tune) + len(test) == len(QUERIES)
    for type_, n in (("visual", 30), ("speech", 21), ("mixed", 10)):
        n_tune = sum(q.type == type_ for q in tune)
        assert n_tune == n // 2 and sum(q.type == type_ for q in test) == n - n // 2


def test_split_does_not_depend_on_file_order() -> None:
    shuffled = list(QUERIES)
    random.Random(7).shuffle(shuffled)  # noqa: S311
    assert assign_splits(shuffled) == assign_splits(QUERIES)
    # a ordem original é preservada dentro do split
    assert [q.qid for q in select_split(shuffled, "test")] == [
        q.qid for q in shuffled if assign_splits(QUERIES)[q.qid] == "test"
    ]


def test_split_reference_values() -> None:
    """Regressão: o hash (com sal) define o split; mudar o sal mudaria estes valores."""
    assert split_key("q1") == split_key("q1") and len(split_key("q1")) == 64
    four = [gq("a"), gq("b"), gq("c"), gq("d")]
    assigned = assign_splits(four)
    ordered = sorted("abcd", key=split_key)
    assert [assigned[q] for q in ordered] == ["tune", "tune", "test", "test"]


def test_split_all_and_invalid() -> None:
    assert select_split(QUERIES, "all") == list(QUERIES)
    with pytest.raises(ValueError):
        select_split(QUERIES, "dev")  # type: ignore[arg-type]
