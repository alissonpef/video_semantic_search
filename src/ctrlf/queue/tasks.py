"""Functions executed by the RQ worker."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from redis import Redis

from ctrlf.config import Settings, get_settings
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.db.sqlite import open_database
from ctrlf.embed import get_image_embedder, get_speech_embedder
from ctrlf.index.chroma_store import ChromaStore, make_client
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.queue.progress import EventBus, RedisBus
from ctrlf.schemas.jobs import JobError, JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.tasks import ChaptersTask, IndexVideoTask
from ctrlf.schemas.videos import VideoStatus

log = logging.getLogger(__name__)


def build_runtime(settings: Settings) -> Runtime:
    """Real worker dependencies: Chroma in server mode + Redis pub/sub."""
    store = ChromaStore(
        make_client(settings),
        get_image_embedder(settings).slug,
        get_speech_embedder(settings).slug,
    )
    bus = RedisBus(Redis.from_url(settings.redis_url))
    return Runtime(settings, store, Models(settings), bus=bus)


def run_index_video(payload_json: str) -> str:
    """Entrypoint for the ``index_video`` task. Failures are recorded in ``jobs``; never raises."""
    task = IndexVideoTask.model_validate_json(payload_json)
    settings = get_settings()
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    conn = open_database(settings.sqlite_path)
    try:
        status: JobStatus = execute(build_runtime(settings), task, conn)
    finally:
        conn.close()
    return status.value


def mark_interrupted(
    sqlite_path: Path | str, payload_json: str, reason: str, bus: EventBus | None = None
) -> bool:
    """RQ gave up on the job without the executor recording the outcome (2 h timeout, OOM kill,
    worker restart). Without this the job would stay ``running`` forever: SSE would never emit
    ``done`` and deduplication would keep returning the dead job on every re-upload.
    """
    task = IndexVideoTask.model_validate_json(payload_json)
    conn = open_database(sqlite_path)
    try:
        jobs = JobRepo(conn)
        row = jobs.get_row(task.job_id)
        stage = Stage(row["stage"]) if row and row["stage"] else None
        error = JobError(
            code=ErrorCode.STAGE_FAILED,
            message=f"Worker interrupted indexing: {reason}",
            stage=stage,
        )
        if not jobs.fail_if_active(task.job_id, error):
            return False  # already terminal (executor recorded it) or job deleted
        VideoRepo(conn).set_status(task.video_id, VideoStatus.FAILED)
        progress = float(row["progress"]) if row else 0.0
    finally:
        conn.close()
    if bus is not None:
        bus.publish(
            task.job_id,
            "done",
            {"job_id": task.job_id, "status": JobStatus.FAILED.value, "progress": progress},
        )
    log.error(error.message, extra={"job_id": task.job_id, "video_id": task.video_id})
    return True


def _payload_of(job: Any) -> str | None:
    args = getattr(job, "args", None) or ()
    return args[0] if args and isinstance(args[0], str) else None


def _mark_rq_job(job: Any, reason: str) -> None:
    payload = _payload_of(job)
    if payload is None:
        return
    settings = get_settings()
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    bus = RedisBus(Redis.from_url(settings.redis_url))
    if _is_chapters_payload(payload):
        mark_chapters_interrupted(settings.sqlite_path, payload, reason, bus)
        return
    mark_interrupted(settings.sqlite_path, payload, reason, bus)


def on_index_failure(job: Any, _connection: Any, exc_type: Any, exc_value: Any, _tb: Any) -> None:
    """RQ ``on_failure`` callback (job timeout or job abandoned by a dead worker)."""
    name = getattr(exc_type, "__name__", None) or "error"
    _mark_rq_job(job, f"{name}: {exc_value}" if exc_value else name)


def on_work_horse_killed(job: Any, _retpid: int, ret_val: int, _rusage: Any) -> None:
    """RQ work-horse died (e.g., OOM); RQ does not call ``on_failure`` in this case."""
    _mark_rq_job(job, f"worker process terminated (code {ret_val})")


# Chapter regeneration support
def _is_chapters_payload(payload_json: str) -> bool:
    try:
        ChaptersTask.model_validate_json(payload_json)
    except ValueError:
        return False
    return True


def run_chapters_task(payload_json: str) -> str:
    """Entrypoint for the ``chapters`` task (regeneration). Failures are recorded in ``jobs``."""
    from ctrlf.pipeline.stage_chapters import execute_chapters  # noqa: PLC0415

    task = ChaptersTask.model_validate_json(payload_json)
    settings = get_settings()
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    conn = open_database(settings.sqlite_path)
    try:
        status: JobStatus = execute_chapters(build_runtime(settings), task, conn)
    finally:
        conn.close()
    return status.value


def mark_chapters_interrupted(
    sqlite_path: Path | str, payload_json: str, reason: str, bus: EventBus | None = None
) -> bool:
    """Like ``mark_interrupted``, without touching the video status (it stays ``ready``)."""
    task = ChaptersTask.model_validate_json(payload_json)
    conn = open_database(sqlite_path)
    try:
        error = JobError(
            code=ErrorCode.STAGE_FAILED,
            message=f"Worker interrupted chapter generation: {reason}",
            stage=Stage.CHAPTERS,
        )
        if not JobRepo(conn).fail_if_active(task.job_id, error):
            return False
    finally:
        conn.close()
    if bus is not None:
        bus.publish(
            task.job_id,
            "done",
            {"job_id": task.job_id, "status": JobStatus.FAILED.value, "progress": 0.0},
        )
    log.error(error.message, extra={"job_id": task.job_id, "video_id": task.video_id})
    return True


def on_chapters_failure(job: Any, connection: Any, exc_type: Any, exc_value: Any, tb: Any) -> None:
    """RQ ``on_failure`` callback for the ``chapters`` queue."""
    on_index_failure(job, connection, exc_type, exc_value, tb)  # _mark_rq_job dispatches by payload
