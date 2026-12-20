"""Atomic job state transitions: retry, cancellation, and completion.

The API (retry/cancel) and the worker (executor) write to the same ``jobs`` row from separate
processes; each transition is a conditional ``UPDATE ... WHERE status IN (...)`` so that a
cancellation is never overwritten by a late ``running``/``succeeded`` update from the worker.
"""

from __future__ import annotations

import sqlite3

from ctrlf.db.repo import _now_sql
from ctrlf.schemas.jobs import JobError, JobStatus

_Q = JobStatus.QUEUED.value
_R = JobStatus.RUNNING.value
_C = JobStatus.CANCELLED.value


class JobControl:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _update(self, sql: str, params: tuple[object, ...]) -> bool:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur.rowcount > 0

    def status(self, job_id: str) -> JobStatus | None:
        row = self.conn.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        return JobStatus(row["status"]) if row else None

    def is_cancelled(self, job_id: str) -> bool:
        return self.status(job_id) is JobStatus.CANCELLED

    # ------------------------------------------------------------- worker
    def claim(self, job_id: str) -> bool:
        """Same as ``JobRepo.start``, except returns False if the job was already cancelled."""
        return self._update(
            f"UPDATE jobs SET status=?, attempts=attempts+1, error_code=NULL, error_message=NULL,"  # noqa: S608
            f" started_at=COALESCE(started_at, {_now_sql()}), finished_at=NULL"
            f" WHERE id=? AND status != ?",
            (_R, job_id, _C),
        )

    def finish_running(self, job_id: str, status: JobStatus, error: JobError | None = None) -> bool:
        """Same as ``JobRepo.finish``, only if the job is still ``running``."""
        progress_sql = ", progress=1.0, stage_progress=1.0" if status is JobStatus.SUCCEEDED else ""
        return self._update(
            f"UPDATE jobs SET status=?, error_code=?, error_message=?, finished_at={_now_sql()}"  # noqa: S608
            f"{progress_sql} WHERE id=? AND status=?",
            (
                status.value,
                error.code.value if error else None,
                error.message if error else None,
                job_id,
                _R,
            ),
        )

    # ---------------------------------------------------------------- API
    def requeue_failed(self, job_id: str, payload_json: str) -> bool:
        """Retry: ``failed`` -> ``queued`` with new payload (``resume=true``). Atomic."""
        return self._update(
            "UPDATE jobs SET status=?, error_code=NULL, error_message=NULL, finished_at=NULL,"
            " payload_json=?, message=? WHERE id=? AND status=?",
            (_Q, payload_json, "retry queued", job_id, JobStatus.FAILED.value),
        )

    def restore_failed(self, job_id: str, error: JobError | None, payload_json: str) -> None:
        """Undo ``requeue_failed`` when the queue rejects enqueueing."""
        self._update(
            f"UPDATE jobs SET status=?, error_code=?, error_message=?, payload_json=?,"  # noqa: S608
            f" finished_at={_now_sql()} WHERE id=? AND status=?",
            (
                JobStatus.FAILED.value,
                error.code.value if error else None,
                error.message if error else None,
                payload_json,
                job_id,
                _Q,
            ),
        )

    def cancel(self, job_id: str, expected: JobStatus) -> bool:
        """``queued``/``running`` -> ``cancelled`` if status is still ``expected``."""
        return self._update(
            f"UPDATE jobs SET status=?, message=?, finished_at={_now_sql()}"  # noqa: S608
            " WHERE id=? AND status=?",
            (_C, "cancelled by user", job_id, expected.value),
        )
