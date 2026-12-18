"""Recuperação da fala: e5 semântico e BM25 (PRD 5.11 itens 2 e 3)."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from ctrlf.embed.base import SpeechEmbedder
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.index.fts import search_bm25

SPEECH_N_RESULTS = 50


@dataclass(frozen=True)
class SpeechItem:
    video_id: str
    t_start: float
    t_end: float
    score: float  # sem: similaridade (maior = melhor); bm25: valor do FTS5 (menor = melhor)
    text: str


def retrieve_speech_sem(
    store: ChromaStore,
    embedder: SpeechEmbedder,
    query: str,
    video_ids: Sequence[str] | None = None,
    n: int = SPEECH_N_RESULTS,
) -> list[SpeechItem]:
    q = embedder.embed_queries([query])[0]
    return [
        SpeechItem(
            h.metadata["video_id"],
            float(h.metadata["t_start"]),
            float(h.metadata["t_end"]),
            h.similarity,
            h.document or "",
        )
        for h in store.query_speech(q, n=n, video_ids=video_ids)
    ]


def retrieve_speech_bm25(
    conn: sqlite3.Connection,
    query: str,
    video_ids: Sequence[str] | None = None,
    n: int = SPEECH_N_RESULTS,
) -> list[SpeechItem]:
    return [
        SpeechItem(h.video_id, h.t_start, h.t_end, h.score, h.text)
        for h in search_bm25(conn, query, limit=n, video_ids=video_ids)
    ]


_WORD = re.compile(r"\w+", re.UNICODE)


_MIN_TOKEN_LEN = 2


def _norm_tokens(text: str) -> set[str]:
    stripped = "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn"
    )
    return {t for t in _WORD.findall(stripped) if len(t) > _MIN_TOKEN_LEN}


def refine_to_segment(
    segments: Sequence[tuple[float, float, str]], query: str, window_start: float
) -> float:
    """``t_best`` de um hit semântico (janela de ~30 s): início do segmento da janela com maior
    sobreposição de termos com a consulta; sem sobreposição, o início da própria janela."""
    q = _norm_tokens(query)
    best_t, best_overlap = window_start, 0
    for t_start, _t_end, text in segments:
        overlap = len(q & _norm_tokens(text))
        if overlap > best_overlap:
            best_t, best_overlap = t_start, overlap
    return best_t
