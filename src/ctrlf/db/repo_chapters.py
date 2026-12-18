"""Repositório dos capítulos (tabela ``chapters``) e leitura das classes de ``tracks``."""

from __future__ import annotations

import json
import sqlite3
from builtins import list as builtin_list
from collections.abc import Sequence

from ctrlf.schemas.chapters import Chapter


class ChapterRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def replace(self, video_id: str, chapters: Sequence[Chapter]) -> None:
        """Substitui todos os capítulos do vídeo numa transação (regeneração idempotente)."""
        with self.conn:
            self.conn.execute("DELETE FROM chapters WHERE video_id=?", (video_id,))
            self.conn.executemany(
                "INSERT INTO chapters(video_id, idx, t_start, t_end, title, summary,"
                " keywords_json, source) VALUES (?,?,?,?,?,?,?,?)",
                [
                    (
                        video_id,
                        c.idx,
                        c.t_start,
                        c.t_end,
                        c.title,
                        c.summary,
                        json.dumps(c.keywords, ensure_ascii=False),
                        c.source,
                    )
                    for c in chapters
                ],
            )

    def list(self, video_id: str) -> list[Chapter]:
        rows = self.conn.execute(
            "SELECT * FROM chapters WHERE video_id=? ORDER BY idx", (video_id,)
        ).fetchall()
        return [
            Chapter(
                idx=r["idx"],
                t_start=r["t_start"],
                t_end=r["t_end"],
                title=r["title"],
                summary=r["summary"],
                keywords=json.loads(r["keywords_json"] or "[]"),
                source=r["source"],
            )
            for r in rows
        ]

    def top_classes(
        self, video_id: str, t_start: float, t_end: float, k: int = 3
    ) -> builtin_list[str]:
        """Classes dos tracks que intersectam o intervalo, por tempo total de sobreposição."""
        rows = self.conn.execute(
            "SELECT cls, SUM(MIN(t_end, :b) - MAX(t_start, :a)) AS overlap, COUNT(*) AS n"
            " FROM tracks WHERE video_id=:v AND t_end >= :a AND t_start <= :b"
            " GROUP BY cls ORDER BY overlap DESC, n DESC, cls LIMIT :k",
            {"v": video_id, "a": t_start, "b": t_end, "k": k},
        ).fetchall()
        return [r["cls"] for r in rows]
