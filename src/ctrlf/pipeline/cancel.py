"""Cooperative cancellation of indexing jobs (RF-27) and cleanup of job outputs.

Semantics (docs/adr/, D-ADR-15): the job moves to ``cancelled`` and the video
to ``failed``; derived data (Chroma embeddings, scene/frame/speech/detection/
chapter rows, thumbnails, and crops) are discarded, because a cancelled job cannot be resumed
(``POST /jobs/{id}:retry`` only accepts ``failed``) and partial hits would appear in search.
The video file and the row in ``videos`` remain: ``DELETE /videos/{id}`` removes everything.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from collections.abc import Callable
from typing import Any

from ctrlf.config import Settings
from ctrlf.db.repo_job_control import JobControl

log = logging.getLogger(__name__)

CHECK_INTERVAL_S = 0.5
DERIVED_TABLES = (
    "speech_windows",
    "transcript_segments",
    "detections",
    "tracks",
    "chapters",
    "frames",
    "scenes",
)


class JobCancelled(Exception):
    """Raised inside a stage when the job was cancelled (checked in ``ctx.progress``)."""


class CancelToken:
    """Polls job status in SQLite at most every ``interval_s`` (unless ``force`` is set)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        interval_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.control = JobControl(conn)
        self.job_id = job_id
        self.interval_s = CHECK_INTERVAL_S if interval_s is None else interval_s
        self.clock = clock
        self._last = float("-inf")

    def raise_if_cancelled(self, *, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last < self.interval_s:
            return
        self._last = now
        if self.control.is_cancelled(self.job_id):
            raise JobCancelled(self.job_id)


def discard_derived(
    settings: Settings, store: Any, conn: sqlite3.Connection, video_id: str
) -> None:
    """Remove indexing outputs while keeping the video. Idempotent; tolerates Chroma down."""
    try:
        store.delete_video(video_id)
    except Exception:  # Chroma being down must not prevent job cancellation
        log.exception(
            "failed to clean up embeddings for cancelled job", extra={"video_id": video_id}
        )
    for table in DERIVED_TABLES:  # fixed names (not user input)
        conn.execute(f"DELETE FROM {table} WHERE video_id=?", (video_id,))  # noqa: S608
    conn.commit()
    shutil.rmtree(settings.thumbs_dir / video_id, ignore_errors=True)
    shutil.rmtree(settings.crops_dir / video_id, ignore_errors=True)
