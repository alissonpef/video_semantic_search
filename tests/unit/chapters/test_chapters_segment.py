"""Segmentação de capítulos (PRD 5.12, itens 1-3)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ctrlf.chapters.segment import (
    Boundary,
    SceneSpan,
    Speech,
    boundary_score,
    context_text,
    score_boundaries,
    segment,
    select_cuts,
    speech_gap,
    target_count,
)


@pytest.mark.parametrize(
    ("duration", "n"),
    [(30, 2), (290, 2), (300, 3), (600, 5), (1500, 13), (3600, 15)],  # 300/120 = 2,5 → 3
)
def test_target_count_is_clamped(duration: float, n: int) -> None:
    assert target_count(duration) == n


def test_boundary_score_formula() -> None:
    # 0.5*(1-0.2) + 0.3*(1-0.5) + 0.2*min(1.5/3, 1) = 0.4 + 0.15 + 0.1
    assert boundary_score(0.2, 0.5, 1.5).score == pytest.approx(0.65)
    assert boundary_score(1.0, None, 10.0).score == pytest.approx(0.2)  # sem fala: termo T = 0
    assert boundary_score(None, None, 0.0).score == 0.0


def test_speech_gap_and_context() -> None:
    speech = [Speech(0, 10, "a"), Speech(12, 20, "b"), Speech(30, 100, "c")]
    assert speech_gap(11.0, speech, 200) == pytest.approx(2.0)
    assert speech_gap(15.0, speech, 200) == 0.0  # fala atravessa o corte
    assert speech_gap(150.0, speech, 200) == pytest.approx(100.0)  # silêncio até o fim
    assert context_text(30.0, speech, before=True) == "a b"
    assert context_text(30.0, speech, before=False) == "c"


def test_score_boundaries_uses_scene_and_text_embeddings() -> None:
    scenes = [SceneSpan(0, 0, 100), SceneSpan(1, 100, 200), SceneSpan(2, 200, 300)]
    embs = {0: np.array([1.0, 0, 0]), 1: np.array([1.0, 0, 0]), 2: np.array([0, 1.0, 0])}
    speech = [Speech(50, 99, "gatos"), Speech(101, 150, "gatos"), Speech(250, 290, "carros")]

    def embed(texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] if "carros" not in t else [0.0, 1.0] for t in texts])

    b = score_boundaries(scenes, embs, speech, 300, embed)
    assert [x.t for x in b] == [100, 200]
    assert b[0].score == pytest.approx(0.2 * 2 / 3)  # mesma cena, mesmo assunto, gap 2 s
    assert b[1].visual == pytest.approx(0.5) and b[1].text == pytest.approx(0.3)
    assert b[1].gap == pytest.approx(0.2)


def test_select_respects_target_min_and_order() -> None:
    bounds = [Boundary(t, s) for t, s in [(100, 0.9), (120, 0.95), (300, 0.5), (450, 0.4)]]
    # 600 s ⇒ N = 5 ⇒ até 4 cortes; 100 fica a 20 s de 120 (< 45 s) e é descartado
    assert select_cuts(bounds, 600) == [120, 300, 450]


def test_long_chapter_is_split_at_best_internal_boundary() -> None:
    # 400 s > 300 s ⇒ quebra obrigatória no maior s_i interno que respeita 45 s e não desperdiça
    # capítulo (200; 20 fica a < 45 s do início; 50 e 355 deixariam um lado com > 300 s);
    # depois a gulosa completa N - 1 = 2 cortes com o maior s_i que cabe (50).
    bounds = [
        Boundary(20, 0.99),
        Boundary(50, 0.9),
        Boundary(355, 0.8),
        Boundary(200, 0.1),
        Boundary(300, 0.05),
    ]
    assert select_cuts(bounds, 400) == [50, 200]
    spans = segment(bounds, 400)
    assert all(45 - 1e-6 <= s.duration <= 300 + 1e-6 for s in spans)


def test_segment_without_boundaries_splits_in_the_middle() -> None:
    spans = segment([], 400)  # 1 cena de 400 s > 300 s ⇒ quebra ao meio
    assert [(s.t_start, s.t_end) for s in spans] == [(0, 200), (200, 400)]


def test_short_video_is_single_chapter() -> None:
    spans = segment([Boundary(4.0, 1.0), Boundary(8.0, 1.0)], 12.0)
    assert [(s.idx, s.t_start, s.t_end) for s in spans] == [(0, 0.0, 12.0)]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("max_gap", [40.0, 400.0])
def test_chapters_are_contiguous_and_within_limits_for_long_video(
    seed: int, max_gap: float
) -> None:
    """Critério A2.2 (2 ≤ n ≤ 15, contíguos) para vídeos de 5 a 60 min, cenas curtas ou longas."""
    rng = np.random.default_rng(seed)
    duration = float(rng.uniform(300, 3600))
    cuts = np.cumsum(rng.uniform(3, max_gap, size=2000))
    cuts = cuts[cuts < duration - 1]
    bounds = [
        Boundary(float(t), float(s))
        for t, s in zip(cuts, rng.uniform(0, 1, len(cuts)), strict=True)
    ]
    spans = segment(bounds, duration)
    assert 2 <= len(spans) <= 15
    assert spans[0].t_start == 0 and spans[-1].t_end == pytest.approx(duration)
    assert all(a.t_end == b.t_start for a, b in itertools.pairwise(spans))
    assert all(45 - 1e-6 <= s.duration <= 300 + 1e-6 for s in spans)


def test_single_scene_hour_long_video_fits_15_chapters() -> None:
    spans = segment([], 3600.0)  # sem cortes: só quebras ao meio (eficientes)
    assert len(spans) == 12 and all(s.duration <= 300 + 1e-6 for s in spans)
