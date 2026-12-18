"""Segmentação em capítulos (PRD 5.12, itens 1-3): score das fronteiras e seleção gulosa.

``s_i = 0.5·(1 - cos(E_i, E_{i+1})) + 0.3·(1 - cos(T_antes, T_depois)) + 0.2·min(gap_i / 3 s, 1)``

- ``E``: embedding da cena (coleção ``scenes__*``); sem embedding, o termo visual vale 0.
- ``T``: embedding e5 da fala nos 60 s antes/depois do corte; sem fala em um dos lados, 0.
- ``gap``: silêncio ao redor do corte (0 se um segmento de fala atravessa o corte).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

W_VISUAL, W_TEXT, W_GAP = 0.5, 0.3, 0.2
GAP_NORM_S = 3.0
CONTEXT_S = 60.0
SECONDS_PER_CHAPTER = 120.0
MIN_CHAPTERS, MAX_CHAPTERS = 2, 15
MIN_CHAPTER_S = 45.0
MAX_CHAPTER_S = 300.0
_EPS = 1e-6


@dataclass(frozen=True)
class SceneSpan:
    idx: int
    t_start: float
    t_end: float


@dataclass(frozen=True)
class Speech:
    t_start: float
    t_end: float
    text: str


@dataclass(frozen=True)
class Boundary:
    t: float  # instante do corte (início da cena i+1)
    score: float
    visual: float = 0.0  # termos já ponderados (diagnóstico)
    text: float = 0.0
    gap: float = 0.0


@dataclass(frozen=True)
class ChapterSpan:
    idx: int
    t_start: float
    t_end: float

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def target_count(duration_s: float) -> int:
    """``N = clamp(round(duração / 120 s), 2, 15)`` (arredondamento half-up)."""
    n = math.floor(duration_s / SECONDS_PER_CHAPTER + 0.5)
    return max(MIN_CHAPTERS, min(MAX_CHAPTERS, n))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 1.0  # sem informação: não conta como mudança
    return float(np.dot(a, b) / (na * nb))


def speech_gap(cut: float, speech: Sequence[Speech], duration_s: float) -> float:
    """Silêncio (s) entre o fim da última fala antes do corte e o início da próxima depois dele."""
    if any(s.t_start < cut < s.t_end for s in speech):
        return 0.0
    before = [s.t_end for s in speech if s.t_end <= cut]
    after = [s.t_start for s in speech if s.t_start >= cut]
    return max(0.0, (min(after) if after else duration_s) - (max(before) if before else 0.0))


def context_text(cut: float, speech: Sequence[Speech], *, before: bool) -> str:
    """Fala que intersecta ``[cut - 60, cut)`` (antes) ou ``[cut, cut + 60)`` (depois)."""
    lo, hi = (cut - CONTEXT_S, cut) if before else (cut, cut + CONTEXT_S)
    return " ".join(s.text for s in speech if s.t_end > lo and s.t_start < hi and s.text.strip())


def boundary_score(visual_cos: float | None, text_cos: float | None, gap_s: float) -> Boundary:
    visual = W_VISUAL * (1.0 - visual_cos) if visual_cos is not None else 0.0
    text = W_TEXT * (1.0 - text_cos) if text_cos is not None else 0.0
    gap = W_GAP * min(gap_s / GAP_NORM_S, 1.0)
    return Boundary(0.0, visual + text + gap, visual, text, gap)


def score_boundaries(
    scenes: Sequence[SceneSpan],
    scene_embs: Mapping[int, np.ndarray],
    speech: Sequence[Speech],
    duration_s: float,
    embed_texts: Callable[[list[str]], np.ndarray] | None,
) -> list[Boundary]:
    """Um ``Boundary`` por corte entre cenas consecutivas."""
    ordered = sorted(scenes, key=lambda s: s.t_start)
    pairs = list(itertools.pairwise(ordered))
    contexts = [
        (
            context_text(b.t_start, speech, before=True),
            context_text(b.t_start, speech, before=False),
        )
        for _, b in pairs
    ]
    unique = sorted({t for pair in contexts for t in pair if t})
    vectors: dict[str, np.ndarray] = {}
    if unique and embed_texts is not None:
        vectors = dict(zip(unique, embed_texts(unique), strict=True))
    out: list[Boundary] = []
    for (a, b), (txt_before, txt_after) in zip(pairs, contexts, strict=True):
        ea, eb = scene_embs.get(a.idx), scene_embs.get(b.idx)
        visual_cos = cosine(ea, eb) if ea is not None and eb is not None else None
        text_cos = None
        if txt_before in vectors and txt_after in vectors:
            text_cos = cosine(vectors[txt_before], vectors[txt_after])
        scored = boundary_score(visual_cos, text_cos, speech_gap(b.t_start, speech, duration_s))
        out.append(Boundary(b.t_start, scored.score, scored.visual, scored.text, scored.gap))
    return out


def _fits(t: float, cuts: Sequence[float], start: float, end: float) -> bool:
    edges = [start, end, *cuts]
    return all(abs(t - e) >= MIN_CHAPTER_S - _EPS for e in edges)


def _pieces(length: float) -> int:
    """Mínimo de capítulos de até 300 s para cobrir ``length``."""
    return max(1, math.ceil(length / MAX_CHAPTER_S - _EPS))


def _efficient(t: float, a: float, b: float) -> bool:
    """Quebrar em ``t`` não aumenta o mínimo de capítulos necessários em ``[a, b]``."""
    return _pieces(t - a) + _pieces(b - t) <= _pieces(b - a)


def _middle_cut(a: float, b: float) -> float:
    """O meio de ``[a, b]`` ou, se o meio desperdiçar capítulos, o ponto eficiente mais próximo."""
    mid, k = (a + b) / 2, _pieces(b - a)
    options = []
    for j in sorted({k // 2, k - k // 2}):
        lo, hi = b - MAX_CHAPTER_S * (k - j), a + MAX_CHAPTER_S * j
        options.append(min(max(mid, lo), hi))
    return min(options, key=lambda t: abs(t - mid))


def _split_long(
    cuts: list[float], boundaries: Sequence[Boundary], duration_s: float
) -> list[float]:
    """Capítulo > 300 s: quebra no maior ``s_i`` interno (respeitando 45 s) ou ao meio.

    Só são aceitas quebras "eficientes" (que não aumentam o mínimo de capítulos do trecho), para
    que vídeos de até 75 min caibam em 15 capítulos (docs/adr/, capítulos)."""
    cuts = sorted(cuts)
    while True:
        edges = [0.0, *cuts, duration_s]
        long = next(
            ((a, b) for a, b in itertools.pairwise(edges) if b - a > MAX_CHAPTER_S + _EPS),
            None,
        )
        if long is None:
            return cuts
        a, b = long
        inside = [
            x for x in boundaries if a < x.t < b and _fits(x.t, [], a, b) and _efficient(x.t, a, b)
        ]
        cut = max(inside, key=lambda x: (x.score, -x.t)).t if inside else _middle_cut(a, b)
        cuts = sorted([*cuts, cut])


def select_cuts(boundaries: Sequence[Boundary], duration_s: float) -> list[float]:
    """Quebras obrigatórias (> 300 s) primeiro; depois gulosa pelas maiores ``s_i`` até ``N - 1``
    cortes no total, sem criar capítulo < 45 s. Assim N ≤ 15 sempre que a duração ≤ 75 min."""
    wanted = target_count(duration_s) - 1
    cuts = _split_long([], boundaries, duration_s)
    for b in sorted(boundaries, key=lambda x: (-x.score, x.t)):
        if len(cuts) >= wanted:
            break
        if 0.0 < b.t < duration_s and b.t not in cuts and _fits(b.t, cuts, 0.0, duration_s):
            cuts.append(b.t)
    return sorted(cuts)


def spans_from_cuts(cuts: Sequence[float], duration_s: float) -> list[ChapterSpan]:
    edges = [0.0, *sorted(cuts), duration_s]
    return [ChapterSpan(i, a, b) for i, (a, b) in enumerate(itertools.pairwise(edges))]


def segment(boundaries: Sequence[Boundary], duration_s: float) -> list[ChapterSpan]:
    if duration_s <= 0:
        return []
    return spans_from_cuts(select_cuts(boundaries, duration_s), duration_s)
