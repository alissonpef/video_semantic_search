"""Repositórios SQLite (vídeos, jobs, cenas, frames, transcrição, janelas de fala)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ctrlf.schemas.jobs import (
    STAGE_WEIGHTS,
    JobError,
    JobProgress,
    JobStatus,
    Stage,
)
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.videos import VideoOut, VideoSource, VideoStatus


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _now_sql() -> str:
    return "strftime('%Y-%m-%dT%H:%M:%fZ','now')"


class VideoRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def create(  # noqa: PLR0913
        self,
        video_id: str,
        *,
        source: VideoSource,
        source_ref: str | None = None,
        youtube_id: str | None = None,
        sha256: str | None = None,
        title: str | None = None,
        license: str = "unknown",
        file_path: str | None = None,
        cloud_vlm_allowed: bool = False,
    ) -> None:
        self.conn.execute(
            "INSERT INTO videos(id, source, source_ref, youtube_id, sha256, title, license,"
            " file_path, cloud_vlm_allowed) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                video_id,
                source.value,
                source_ref,
                youtube_id,
                sha256,
                title,
                license,
                file_path,
                int(cloud_vlm_allowed),
            ),
        )
        self.conn.commit()

    def get(self, video_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM videos WHERE id=?", (video_id,)
        ).fetchone()
        return row

    def get_by_sha256(self, sha256: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM videos WHERE sha256=?", (sha256,)
        ).fetchone()
        return row

    def get_by_youtube_id(self, youtube_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM videos WHERE youtube_id=?", (youtube_id,)
        ).fetchone()
        return row

    def existing_ids(self, video_ids: Iterable[str]) -> set[str]:
        """Subconjunto de ``video_ids`` que existe em ``videos``."""
        wanted = list(dict.fromkeys(video_ids))
        found: set[str] = set()
        for start in range(0, len(wanted), 500):  # limite de parâmetros do SQLite
            chunk = wanted[start : start + 500]
            rows = self.conn.execute(
                f"SELECT id FROM videos WHERE id IN ({','.join('?' * len(chunk))})",  # noqa: S608
                chunk,
            ).fetchall()
            found.update(r["id"] for r in rows)
        return found

    def list(self, status: VideoStatus | None = None) -> list[sqlite3.Row]:
        if status is None:
            return self.conn.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
        return self.conn.execute(
            "SELECT * FROM videos WHERE status=? ORDER BY created_at DESC", (status.value,)
        ).fetchall()

    def update_probe(  # noqa: PLR0913
        self,
        video_id: str,
        *,
        duration_s: float,
        fps: float | None,
        width: int | None,
        height: int | None,
        has_audio: bool,
    ) -> None:
        self.conn.execute(
            f"UPDATE videos SET duration_s=?, fps=?, width=?, height=?, has_audio=?,"  # noqa: S608
            f" updated_at={_now_sql()} WHERE id=?",
            (duration_s, fps, width, height, int(has_audio), video_id),
        )
        self.conn.commit()

    def update_fields(self, video_id: str, **fields: Any) -> None:
        allowed = {"file_path", "title", "source_ref", "youtube_id", "sha256", "license"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"campos não atualizáveis: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(
            f"UPDATE videos SET {assignments}, updated_at={_now_sql()} WHERE id=?",  # noqa: S608
            (*fields.values(), video_id),
        )
        self.conn.commit()

    def set_status(self, video_id: str, status: VideoStatus) -> None:
        self.conn.execute(
            f"UPDATE videos SET status=?, updated_at={_now_sql()} WHERE id=?",  # noqa: S608
            (status.value, video_id),
        )
        self.conn.commit()

    def delete(self, video_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM videos WHERE id=?", (video_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def counts(self, video_id: str) -> dict[str, int]:
        q = (
            "SELECT (SELECT COUNT(*) FROM scenes WHERE video_id=:v) AS n_scenes,"
            " (SELECT COUNT(*) FROM frames WHERE video_id=:v) AS n_frames,"
            " (SELECT COUNT(*) FROM transcript_segments WHERE video_id=:v) AS n_segments"
        )
        return dict(self.conn.execute(q, {"v": video_id}).fetchone())

    def to_out(self, row: sqlite3.Row) -> VideoOut:
        has_audio = row["has_audio"]
        return VideoOut(
            id=row["id"],
            source=VideoSource(row["source"]),
            source_ref=row["source_ref"],
            title=row["title"],
            license=row["license"],
            duration_s=row["duration_s"],
            fps=row["fps"],
            width=row["width"],
            height=row["height"],
            has_audio=None if has_audio is None else bool(has_audio),
            status=VideoStatus(row["status"]),
            cloud_vlm_allowed=bool(row["cloud_vlm_allowed"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            stream_url=f"/videos/{row['id']}/stream",
            **self.counts(row["id"]),
        )


class JobRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def create(
        self, job_id: str, video_id: str, kind: str, payload_json: str, rq_job_id: str | None = None
    ) -> None:
        self.conn.execute(
            "INSERT INTO jobs(id, video_id, kind, status, payload_json, rq_job_id)"
            " VALUES (?,?,?,?,?,?)",
            (job_id, video_id, kind, JobStatus.QUEUED.value, payload_json, rq_job_id),
        )
        self.conn.commit()

    def get_row(self, job_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM jobs WHERE id=?", (job_id,)
        ).fetchone()
        return row

    def payload(self, job_id: str) -> str:
        row = self.get_row(job_id)
        if row is None:
            raise KeyError(job_id)
        payload: str = row["payload_json"]
        return payload

    def latest_for_video(self, video_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM jobs WHERE video_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (video_id,),
        ).fetchone()
        return row

    def set_rq_id(self, job_id: str, rq_job_id: str) -> None:
        self.conn.execute("UPDATE jobs SET rq_job_id=? WHERE id=?", (rq_job_id, job_id))
        self.conn.commit()

    def start(self, job_id: str) -> None:
        self.conn.execute(
            f"UPDATE jobs SET status=?, attempts=attempts+1, error_code=NULL, error_message=NULL,"  # noqa: S608
            f" started_at=COALESCE(started_at, {_now_sql()}), finished_at=NULL WHERE id=?",
            (JobStatus.RUNNING.value, job_id),
        )
        self.conn.commit()

    def set_progress(
        self,
        job_id: str,
        *,
        stage: Stage | None,
        stage_progress: float,
        progress: float,
        message: str | None,
    ) -> None:
        self.conn.execute(
            "UPDATE jobs SET stage=?, stage_progress=?, progress=?, message=? WHERE id=?",
            (
                stage.value if stage else None,
                min(max(stage_progress, 0.0), 1.0),
                min(max(progress, 0.0), 1.0),
                message,
                job_id,
            ),
        )
        self.conn.commit()

    def stages_done(self, job_id: str) -> list[Stage]:
        row = self.get_row(job_id)
        return [Stage(s) for s in json.loads(row["stages_done"])] if row else []

    def mark_stage_done(self, job_id: str, stage: Stage, seconds: float) -> None:
        row = self.get_row(job_id)
        if row is None:
            raise KeyError(job_id)
        done = json.loads(row["stages_done"])
        if stage.value not in done:
            done.append(stage.value)
        metrics = json.loads(row["metrics_json"] or "{}")
        metrics.setdefault("stage_seconds", {})[stage.value] = round(seconds, 3)
        self.conn.execute(
            "UPDATE jobs SET stages_done=?, metrics_json=? WHERE id=?",
            (json.dumps(done), json.dumps(metrics), job_id),
        )
        self.conn.commit()

    def merge_metrics(self, job_id: str, extra: dict[str, Any]) -> None:
        row = self.get_row(job_id)
        if row is None:
            raise KeyError(job_id)
        metrics = {**json.loads(row["metrics_json"] or "{}"), **extra}
        self.conn.execute(
            "UPDATE jobs SET metrics_json=? WHERE id=?", (json.dumps(metrics), job_id)
        )
        self.conn.commit()

    def finish(
        self,
        job_id: str,
        status: JobStatus,
        *,
        error: JobError | None = None,
    ) -> None:
        progress_sql = ", progress=1.0, stage_progress=1.0" if status is JobStatus.SUCCEEDED else ""
        self.conn.execute(
            f"UPDATE jobs SET status=?, error_code=?, error_message=?, finished_at={_now_sql()}"  # noqa: S608
            f"{progress_sql} WHERE id=?",
            (
                status.value,
                error.code.value if error else None,
                error.message if error else None,
                job_id,
            ),
        )
        self.conn.commit()

    def fail_if_active(self, job_id: str, error: JobError) -> bool:
        """Marca ``failed`` só se o job ainda estiver ``queued``/``running`` (atômico).

        Usado quando o processo do worker morre sem que o executor registre o desfecho.
        """
        cur = self.conn.execute(
            f"UPDATE jobs SET status=?, error_code=?, error_message=?,"  # noqa: S608
            f" stage=COALESCE(?, stage), finished_at={_now_sql()}"
            f" WHERE id=? AND status IN (?, ?)",
            (
                JobStatus.FAILED.value,
                error.code.value,
                error.message,
                error.stage.value if error.stage else None,
                job_id,
                JobStatus.QUEUED.value,
                JobStatus.RUNNING.value,
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def to_progress(self, row: sqlite3.Row) -> JobProgress:
        error = None
        if row["error_code"]:
            error = JobError(
                code=ErrorCode(row["error_code"]),
                message=row["error_message"] or "",
                stage=Stage(row["stage"]) if row["stage"] else None,
            )
        metrics = json.loads(row["metrics_json"] or "{}")
        return JobProgress(
            job_id=row["id"],
            video_id=row["video_id"],
            kind=row["kind"],
            status=JobStatus(row["status"]),
            stage=Stage(row["stage"]) if row["stage"] else None,
            progress=row["progress"],
            stage_progress=row["stage_progress"],
            message=row["message"],
            stages_done=[Stage(s) for s in json.loads(row["stages_done"])],
            eta_seconds=metrics.get("eta_seconds"),
            error=error,
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=_dt(row["started_at"]),
            finished_at=_dt(row["finished_at"]),
        )

    def get(self, job_id: str) -> JobProgress | None:
        row = self.get_row(job_id)
        return self.to_progress(row) if row else None


def global_progress(
    active_stages: Sequence[Stage], done: Iterable[Stage], current: Stage | None, stage_p: float
) -> float:
    """Progresso global: pesos dos estágios ativos renormalizados para somar 1."""
    total = sum(STAGE_WEIGHTS[s] for s in active_stages)
    if total <= 0:
        return 0.0
    done_set = set(done)
    acc = sum(STAGE_WEIGHTS[s] for s in active_stages if s in done_set)
    if current is not None and current in active_stages and current not in done_set:
        acc += STAGE_WEIGHTS[current] * min(max(stage_p, 0.0), 1.0)
    return min(acc / total, 1.0)


@dataclass(frozen=True)
class SceneRow:
    idx: int
    t_start: float
    t_end: float
    keyframe_id: str | None = None


@dataclass(frozen=True)
class FrameRow:
    id: str
    t_sec: float
    scene_idx: int | None
    source: str
    thumb_path: str


class MediaRepo:
    """Cenas, frames, transcrição e janelas de fala. Escritas são substituições idempotentes."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    # --- cenas ---
    def replace_scenes(self, video_id: str, scenes: Sequence[SceneRow]) -> None:
        self.conn.execute("DELETE FROM scenes WHERE video_id=?", (video_id,))
        self.conn.executemany(
            "INSERT INTO scenes(video_id, idx, t_start, t_end, keyframe_id) VALUES (?,?,?,?,?)",
            [(video_id, s.idx, s.t_start, s.t_end, s.keyframe_id) for s in scenes],
        )
        self.conn.commit()

    def scenes(self, video_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM scenes WHERE video_id=? ORDER BY idx", (video_id,)
        ).fetchall()

    def set_scene_keyframe(self, video_id: str, idx: int, keyframe_id: str) -> None:
        self.conn.execute(
            "UPDATE scenes SET keyframe_id=? WHERE video_id=? AND idx=?",
            (keyframe_id, video_id, idx),
        )
        self.conn.commit()

    # --- frames ---
    def replace_frames(self, video_id: str, frames: Sequence[FrameRow]) -> None:
        self.conn.execute("DELETE FROM frames WHERE video_id=?", (video_id,))
        self.conn.executemany(
            "INSERT INTO frames(id, video_id, t_sec, scene_idx, source, thumb_path)"
            " VALUES (?,?,?,?,?,?)",
            [(f.id, video_id, f.t_sec, f.scene_idx, f.source, f.thumb_path) for f in frames],
        )
        self.conn.commit()

    def frames(self, video_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM frames WHERE video_id=? ORDER BY t_sec", (video_id,)
        ).fetchall()

    def get_frame(self, frame_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM frames WHERE id=?", (frame_id,)
        ).fetchone()
        return row

    def nearest_frame(self, video_id: str, t_sec: float) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM frames WHERE video_id=? ORDER BY ABS(t_sec-?) LIMIT 1",
            (video_id, t_sec),
        ).fetchone()
        return row

    def mark_frames_embedded(self, frame_ids: Sequence[str], embedded: bool = True) -> None:
        self.conn.executemany(
            "UPDATE frames SET embedded=? WHERE id=?", [(int(embedded), fid) for fid in frame_ids]
        )
        self.conn.commit()

    def delete_frames(self, frame_ids: Sequence[str]) -> None:
        self.conn.executemany("DELETE FROM frames WHERE id=?", [(fid,) for fid in frame_ids])
        self.conn.commit()

    # --- transcrição ---
    def replace_transcript(
        self, video_id: str, segments: Sequence[dict[str, Any]], source: str
    ) -> None:
        self.conn.execute("DELETE FROM transcript_segments WHERE video_id=?", (video_id,))
        self.conn.executemany(
            "INSERT INTO transcript_segments(video_id, t_start, t_end, text, lang, source,"
            " avg_logprob) VALUES (?,?,?,?,?,?,?)",
            [
                (
                    video_id,
                    s["t_start"],
                    s["t_end"],
                    s["text"],
                    s.get("lang"),
                    source,
                    s.get("avg_logprob"),
                )
                for s in segments
            ],
        )
        self.conn.commit()

    def transcript(self, video_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM transcript_segments WHERE video_id=? ORDER BY t_start, id", (video_id,)
        ).fetchall()

    # --- janelas de fala ---
    def replace_speech_windows(self, video_id: str, windows: Sequence[dict[str, Any]]) -> None:
        self.conn.execute("DELETE FROM speech_windows WHERE video_id=?", (video_id,))
        self.conn.executemany(
            "INSERT INTO speech_windows(id, video_id, t_start, t_end, text) VALUES (?,?,?,?,?)",
            [(w["id"], video_id, w["t_start"], w["t_end"], w["text"]) for w in windows],
        )
        self.conn.commit()

    def speech_windows(self, video_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM speech_windows WHERE video_id=? ORDER BY t_start", (video_id,)
        ).fetchall()

    def speech_window(self, window_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self.conn.execute(
            "SELECT * FROM speech_windows WHERE id=?", (window_id,)
        ).fetchone()
        return row
