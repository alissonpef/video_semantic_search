"""Repositório de ``detections`` e ``tracks`` (PRD 5.9, RF-25); escrita idempotente."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackRow:
    track_id: int
    cls: str
    t_start: float
    t_end: float
    n_obs: int
    best_conf: float
    best_frame_t: float


@dataclass(frozen=True)
class DetectionRow:
    """Caixa normalizada em [0, 1]; ``track_id`` nulo = detecção não confirmada por um track."""

    t_sec: float
    track_id: int | None
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


class TrackRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def replace(
        self, video_id: str, tracks: Sequence[TrackRow], detections: Sequence[DetectionRow] = ()
    ) -> None:
        """Apaga os tracks/detecções do vídeo e grava os novos numa única transação."""
        with self.conn:
            self.conn.execute("DELETE FROM detections WHERE video_id=?", (video_id,))
            self.conn.execute("DELETE FROM tracks WHERE video_id=?", (video_id,))
            self.conn.executemany(
                "INSERT INTO tracks(video_id, track_id, cls, t_start, t_end, n_obs, best_conf,"
                " best_frame_t) VALUES (?,?,?,?,?,?,?,?)",
                [
                    (
                        video_id,
                        t.track_id,
                        t.cls,
                        t.t_start,
                        t.t_end,
                        t.n_obs,
                        t.best_conf,
                        t.best_frame_t,
                    )
                    for t in tracks
                ],
            )
            self.conn.executemany(
                "INSERT INTO detections(video_id, t_sec, track_id, cls, conf, x1, y1, x2, y2)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (video_id, d.t_sec, d.track_id, d.cls, d.conf, d.x1, d.y1, d.x2, d.y2)
                    for d in detections
                ],
            )

    def tracks(self, video_id: str, cls: str | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM tracks WHERE video_id=?"
        params: list[object] = [video_id]
        if cls:
            sql += " AND cls=?"
            params.append(cls.strip().lower())
        return self.conn.execute(sql + " ORDER BY t_start, track_id", params).fetchall()

    def count_detections(self, video_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM detections WHERE video_id=?", (video_id,)
        ).fetchone()
        return int(row[0])

    def windows_by_video(
        self, video_ids: Iterable[str], classes: Iterable[str]
    ) -> dict[str, list[tuple[float, float]]]:
        """Intervalos ``(t_start, t_end)`` dos tracks das ``classes`` em cada vídeo."""
        vids = sorted(set(video_ids))
        names = sorted({c.strip().lower() for c in classes if c.strip()})
        if not vids or not names:
            return {}
        sql = (
            "SELECT video_id, t_start, t_end FROM tracks"  # noqa: S608
            f" WHERE video_id IN ({','.join('?' * len(vids))})"
            f" AND cls IN ({','.join('?' * len(names))})"
        )
        out: dict[str, list[tuple[float, float]]] = {}
        for row in self.conn.execute(sql, [*vids, *names]):
            out.setdefault(row["video_id"], []).append((row["t_start"], row["t_end"]))
        return out
