"""Server-Sent Events for job progress.

Order matters: subscribe to the bus *before* reading the initial state so no transition is
missed between the two operations; SQLite polling covers unavailable Redis.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from typing import Any

from ctrlf.db.repo import JobRepo
from ctrlf.queue.progress import EventBus, Subscription
from ctrlf.schemas.jobs import TERMINAL_STATUSES, JobProgress

log = logging.getLogger(__name__)

HEARTBEAT_S = 15.0
POLL_S = 1.0


def format_event(event: str, data: dict[str, Any]) -> str:
    """SSE block in the exact contract format: compact JSON on a single ``data:`` line."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _snapshot(job: JobProgress) -> tuple[str, dict[str, Any]]:
    """SQLite state formatted as an event payload (``done`` when terminal)."""
    if job.status in TERMINAL_STATUSES:
        return "done", {"job_id": job.job_id, "status": job.status.value, "progress": job.progress}
    return "progress", {
        "job_id": job.job_id,
        "status": job.status.value,
        "stage": job.stage.value if job.stage else None,
        "progress": job.progress,
        "stage_progress": job.stage_progress,
        "message": job.message,
    }


def _subscribe(bus: EventBus | None, job_id: str) -> Subscription | None:
    if bus is None:
        return None
    try:
        return bus.subscribe(job_id)
    except Exception as exc:  # noqa: BLE001 - fall back to SQLite polling
        log.warning("event bus unavailable, falling back to polling: %s", exc)
        return None


def _poll_snapshot(
    repo: JobRepo, job_id: str, last_sent: tuple[Any, ...]
) -> tuple[str | None, tuple[Any, ...], bool]:
    """Read state from SQLite; returns ``(sse_chunk, last_sent, finished)``."""
    job = repo.get(job_id)
    if job is None:
        return None, last_sent, True
    event, data = _snapshot(job)
    if event == "done":
        return format_event(event, data), last_sent, True
    key = (data["status"], data["stage"], data["progress"], data["message"])
    if key != last_sent:
        return format_event(event, data), key, False
    return None, last_sent, False


def _stream_loop(  # noqa: PLR0913
    repo: JobRepo,
    sub: Subscription | None,
    job_id: str,
    last_sent: tuple[Any, ...],
    *,
    heartbeat_s: float,
    poll_s: float,
    clock: Callable[[], float],
) -> Iterator[str]:
    last_beat = clock()
    while True:
        message = _next_message(sub, poll_s)
        if message is not None:
            event, data = message
            yield format_event(event, data)
            if event == "done":
                return
            last_beat = clock()
            continue
        # Quiet period: check SQLite (covers missed events and unavailable Redis).
        chunk, last_sent, done = _poll_snapshot(repo, job_id, last_sent)
        if chunk is not None:
            yield chunk
            last_beat = clock()
        elif not done and clock() - last_beat >= heartbeat_s:
            yield ": heartbeat\n\n"
            last_beat = clock()
        if done:
            return


def event_stream(  # noqa: PLR0913
    open_conn: Callable[[], sqlite3.Connection],
    bus: EventBus | None,
    job_id: str,
    *,
    heartbeat_s: float = HEARTBEAT_S,
    poll_s: float = POLL_S,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[str]:
    """Yield SSE text. Ends after ``done``. The job must exist (already checked by the route)."""
    sub = _subscribe(bus, job_id)
    conn = open_conn()
    try:
        repo = JobRepo(conn)
        chunk, last_sent, done = _poll_snapshot(repo, job_id, ())
        if chunk is not None:
            yield chunk
        if not done:
            yield from _stream_loop(
                repo,
                sub,
                job_id,
                last_sent,
                heartbeat_s=heartbeat_s,
                poll_s=poll_s,
                clock=clock,
            )
    finally:
        if sub is not None:
            sub.close()
        conn.close()


def _next_message(sub: Subscription | None, poll_s: float) -> tuple[str, dict[str, Any]] | None:
    if sub is None:
        time.sleep(poll_s)
        return None
    try:
        return sub.get(timeout=poll_s)
    except Exception as exc:  # noqa: BLE001 - fall back to SQLite polling
        log.warning("subscription failed, falling back to polling: %s", exc)
        time.sleep(poll_s)
        return None
