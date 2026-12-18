"""Transições de estado de jobs que precisam ser atômicas: retry, cancelamento e conclusão.

A API (retry/cancel) e o worker (executor) escrevem na mesma linha de ``jobs`` em processos
diferentes; cada transição é um ``UPDATE ... WHERE status IN (...)`` condicional, de modo que
um cancelamento nunca é sobrescrito por um ``running``/``succeeded`` atrasado do worker.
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
        """Equivale a ``JobRepo.start``, exceto se o job já foi cancelado (aí devolve False)."""
        return self._update(
            f"UPDATE jobs SET status=?, attempts=attempts+1, error_code=NULL, error_message=NULL,"  # noqa: S608
            f" started_at=COALESCE(started_at, {_now_sql()}), finished_at=NULL"
            f" WHERE id=? AND status != ?",
            (_R, job_id, _C),
        )

    def finish_running(self, job_id: str, status: JobStatus, error: JobError | None = None) -> bool:
        """Equivale a ``JobRepo.finish``, só se o job ainda estiver ``running``."""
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
        """Retry: ``failed`` -> ``queued`` com o novo payload (``resume=true``). Atômico."""
        return self._update(
            "UPDATE jobs SET status=?, error_code=NULL, error_message=NULL, finished_at=NULL,"
            " payload_json=?, message=? WHERE id=? AND status=?",
            (_Q, payload_json, "retry enfileirado", job_id, JobStatus.FAILED.value),
        )

    def restore_failed(self, job_id: str, error: JobError | None, payload_json: str) -> None:
        """Desfaz ``requeue_failed`` quando a fila recusou o enfileiramento."""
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
        """``queued``/``running`` -> ``cancelled`` se o status ainda for ``expected``."""
        return self._update(
            f"UPDATE jobs SET status=?, message=?, finished_at={_now_sql()}"  # noqa: S608
            " WHERE id=? AND status=?",
            (_C, "cancelado pelo usuário", job_id, expected.value),
        )
