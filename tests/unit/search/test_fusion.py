from __future__ import annotations

import pytest

from ctrlf.search.fusion import (
    Candidate,
    bucket_of,
    dense_ranks,
    rrf_fuse,
    temporal_nms,
    window_around,
)

W = {"vis": 1.0, "sem": 1.0, "bm25": 0.7}


def test_fusion_reference() -> None:
    """Caso de referência do PRD 5.11: ordem [B, A, C] e score(B) ≈ 0.04381."""
    fused = rrf_fuse({"vis": ["A", "B"], "sem": ["B"], "bm25": ["C", "B"]}, W, k=60)
    assert [key for key, _ in fused] == ["B", "A", "C"]
    scores = dict(fused)
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61 + 0.7 / 62)
    assert scores["B"] == pytest.approx(0.04381, abs=1e-5)
    assert scores["A"] == pytest.approx(1 / 61) and scores["A"] == pytest.approx(0.01639, abs=1e-5)
    assert scores["C"] == pytest.approx(0.7 / 61) and scores["C"] == pytest.approx(
        0.01148, abs=1e-5
    )


def test_single_modality_modes() -> None:
    assert [k for k, _ in rrf_fuse({"vis": ["A", "B"]}, W)] == ["A", "B"]
    only_speech = rrf_fuse({"sem": ["X"], "bm25": ["X", "Y"]}, W)
    assert [k for k, _ in only_speech] == ["X", "Y"]


def test_zero_weight_removes_modality_influence() -> None:
    fused = dict(rrf_fuse({"vis": ["A"], "bm25": ["B"]}, {"vis": 1.0, "bm25": 0.0}))
    assert fused["B"] == 0.0 and fused["A"] > 0


def test_dense_ranks_use_first_occurrence_of_each_bucket() -> None:
    assert dense_ranks(["x", "y", "x", "z", "y"]) == {"x": 1, "y": 2, "z": 3}


def test_duplicate_items_in_a_list_do_not_double_count() -> None:
    once = dict(rrf_fuse({"vis": ["A", "B"]}, W))
    twice = dict(rrf_fuse({"vis": ["A", "A", "B"]}, W))
    assert once == twice


def test_ties_keep_first_seen_order() -> None:
    fused = rrf_fuse({"vis": ["A"], "sem": ["B"]}, {"vis": 1.0, "sem": 1.0})
    assert [k for k, _ in fused] == ["A", "B"]


@pytest.mark.parametrize(
    ("t", "expected"), [(0.0, 0), (9.99, 0), (10.0, 1), (25.0, 2), (3599.0, 359)]
)
def test_bucket_boundaries(t: float, expected: int) -> None:
    assert bucket_of("v", t, 10.0) == ("v", expected)


def cand(video: str, t: float, score: float) -> Candidate:
    return Candidate(bucket=(video, int(t // 10)), score=score, t_best=t)


def test_temporal_nms_drops_close_hits_in_same_video_only() -> None:
    cands = [cand("v1", 10, 0.9), cand("v1", 20, 0.8), cand("v1", 30, 0.7), cand("v2", 12, 0.6)]
    kept = temporal_nms(cands, 15)
    assert [(c.video_id, c.t_best) for c in kept] == [("v1", 10), ("v1", 30), ("v2", 12)]


def test_nms_boundary_is_inclusive_and_best_score_wins() -> None:
    kept = temporal_nms([cand("v", 0, 0.5), cand("v", 15, 0.4), cand("v", 14.9, 0.45)], 15)
    assert [c.t_best for c in kept] == [0, 15]  # 15 s exatos sobrevivem; 14,9 é descartado


def test_nms_zero_gap_keeps_everything() -> None:
    assert len(temporal_nms([cand("v", 1, 1), cand("v", 1, 0.5)], 0)) == 2


@pytest.mark.parametrize(
    ("t_best", "scene", "expected"),
    [
        (10.0, (4.0, 12.0), (4.0, 12.0)),
        (10.0, (0.0, 100.0), (0.0, 25.0)),
        (50.0, (0.0, 100.0), (35.0, 65.0)),
        (5.0, None, (0.0, 20.0)),
        (10.0, (30.0, 40.0), (10.0, 10.0)),  # cena inconsistente: degenera para o ponto
    ],
)
def test_window_around(
    t_best: float, scene: tuple[float, float] | None, expected: tuple[float, float]
) -> None:
    assert window_around(t_best, scene) == expected
