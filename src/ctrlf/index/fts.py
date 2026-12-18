"""Busca BM25 sobre ``transcript_fts`` (SQLite FTS5), PRD 5.11 item 3."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class FtsHit:
    segment_id: int
    video_id: str
    t_start: float
    t_end: float
    text: str
    score: float  # bm25 do FTS5: menor = melhor


def build_match_query(query: str) -> str | None:
    """Tokeniza e junta ``"termo"`` por ``OR`` (aspas escapadas). ``None`` se não há termos."""
    terms = [t.replace('"', '""') for t in _TOKEN.findall(query)]
    return " OR ".join(f'"{t}"' for t in terms) if terms else None


def search_bm25(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 50,
    video_ids: Sequence[str] | None = None,
) -> list[FtsHit]:
    match = build_match_query(query)
    if match is None or (video_ids is not None and not video_ids):
        return []
    sql = (
        "SELECT s.id, s.video_id, s.t_start, s.t_end, s.text, bm25(transcript_fts) AS score"
        " FROM transcript_fts JOIN transcript_segments s ON s.id = transcript_fts.rowid"
        " WHERE transcript_fts MATCH ?"
    )
    params: list[object] = [match]
    if video_ids is not None:
        sql += f" AND s.video_id IN ({','.join('?' * len(video_ids))})"
        params.extend(video_ids)
    sql += " ORDER BY score LIMIT ?"
    params.append(limit)
    return [FtsHit(*row) for row in conn.execute(sql, params).fetchall()]
