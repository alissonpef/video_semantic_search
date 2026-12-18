"""Repositórios das tabelas ``identifications`` e ``vlm_usage`` (DDL do PRD 5.9)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ctrlf.db.sqlite import connect


class IdentificationRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def insert(  # noqa: PLR0913
        self,
        ident_id: str,
        *,
        video_id: str,
        t_sec: float,
        x: float,
        y: float,
        result_json: str,
        provider: str | None,
        latency_ms: float,
    ) -> None:
        self.conn.execute(
            "INSERT INTO identifications(id, video_id, t_sec, x, y, result_json, provider,"
            " latency_ms) VALUES (?,?,?,?,?,?,?,?)",
            (ident_id, video_id, t_sec, x, y, result_json, provider, latency_ms),
        )
        self.conn.commit()

    def get(self, ident_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM identifications WHERE id=?", (ident_id,)
        ).fetchone()
        return row

    def set_feedback(self, ident_id: str, feedback: str) -> bool:
        cur = self.conn.execute(
            "UPDATE identifications SET user_feedback=? WHERE id=?", (feedback, ident_id)
        )
        self.conn.commit()
        return cur.rowcount > 0


class VlmUsageRepo:
    """Contadores diários por ``(day, provider, model)``; ``day`` no fuso America/Los_Angeles.

    Abre uma conexão por operação: é chamado da thread da requisição e do worker.
    """

    def __init__(self, sqlite_path: str | Path) -> None:
        self.sqlite_path = sqlite_path

    def _bump(self, day: str, provider: str, model: str, column: str) -> None:
        if column not in {"requests", "errors_429"}:
            raise ValueError("Unexpected VLM usage counter")
        conn = connect(self.sqlite_path)
        try:
            conn.execute(
                f"INSERT INTO vlm_usage(day, provider, model, {column}) VALUES (?,?,?,1)"  # noqa: S608
                f" ON CONFLICT(day, provider, model) DO UPDATE SET {column} = {column} + 1",
                (day, provider, model),
            )
            conn.commit()
        finally:
            conn.close()

    def add_request(self, day: str, provider: str, model: str) -> None:
        self._bump(day, provider, model, "requests")

    def add_429(self, day: str, provider: str, model: str) -> None:
        self._bump(day, provider, model, "errors_429")

    def get(self, day: str, provider: str, model: str) -> tuple[int, int]:
        """``(requests, errors_429)`` do dia (zeros se não houver linha)."""
        conn = connect(self.sqlite_path)
        try:
            row = conn.execute(
                "SELECT requests, errors_429 FROM vlm_usage WHERE day=? AND provider=? AND model=?",
                (day, provider, model),
            ).fetchone()
        finally:
            conn.close()
        return (int(row[0]), int(row[1])) if row else (0, 0)
