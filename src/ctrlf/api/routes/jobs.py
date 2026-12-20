from __future__ import annotations

import logging
import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ctrlf.api import sse
from ctrlf.api.deps import get_db, get_services
from ctrlf.api.services import Services
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.db.repo_job_control import JobControl
from ctrlf.db.sqlite import connect
from ctrlf.errors import AppError
from ctrlf.pipeline.cancel import discard_derived
from ctrlf.schemas.jobs import JobProgress, JobStatus
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.tasks import IndexVideoTask
from ctrlf.schemas.videos import VideoStatus

log = logging.getLogger(__name__)
router = APIRouter(tags=["jobs"])
DbDep = Annotated[sqlite3.Connection, Depends(get_db)]


def _job_or_404(conn: sqlite3.Connection, job_id: str) -> JobProgress:
    job = JobRepo(conn).get(job_id)
    if job is None:
        raise AppError(
            ErrorCode.JOB_NOT_FOUND,
            f"Job {job_id} not found.",
            hint="The job_id is returned by POST /videos/upload.",
        )
    return job


@router.get("/jobs/{job_id}", response_model=JobProgress)
def get_job(job_id: str, conn: DbDep) -> JobProgress:
    return _job_or_404(conn, job_id)


@router.get("/jobs/{job_id}/events")
def job_events(
    job_id: str,
    _request: Request,
    conn: DbDep,
    services: Annotated[Services, Depends(get_services)],
) -> StreamingResponse:
    _job_or_404(conn, job_id)
    settings = services.settings
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    sqlite_path = settings.sqlite_path
    stream = sse.event_stream(lambda: connect(sqlite_path), services.bus, job_id)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Retry and cancellation ---
def _conflict(message: str, hint: str) -> AppError:
    # ErrorCode has no dedicated job-conflict code; reuse STAGE_FAILED with HTTP 409.
    return AppError(ErrorCode.STAGE_FAILED, message, hint=hint, status_code=409)


@router.post("/jobs/{job_id}:retry", response_model=JobProgress, status_code=202)
def retry_job(
    job_id: str, conn: DbDep, services: Annotated[Services, Depends(get_services)]
) -> JobProgress:
    """Re-enqueue the job with ``resume=true``; stages in ``stages_done`` are skipped."""
    job = _job_or_404(conn, job_id)
    if job.status is not JobStatus.FAILED or job.kind != "index_video":
        raise _conflict(
            f"Only failed indexing jobs can be retried"
            f" (job {job_id}: {job.kind}, {job.status.value}).",
            hint="Check GET /jobs/{id}; chapters: POST /videos/{id}/chapters:regenerate.",
        )
    jobs, control = JobRepo(conn), JobControl(conn)
    old_payload = jobs.payload(job_id)
    task = IndexVideoTask.model_validate_json(old_payload).model_copy(update={"resume": True})
    if not control.requeue_failed(job_id, task.model_dump_json()):
        raise _conflict(f"Job {job_id} changed state.", hint="Check GET /jobs/{id}.")
    try:
        rq_id = services.queue.enqueue_index(task)  # new RQ id per attempt
    except Exception as exc:
        log.exception("failed to re-enqueue %s", job_id)
        control.restore_failed(job_id, job.error, old_payload)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "The indexing queue is unavailable.",
            hint="Check that Redis is running (GET /health) and try again.",
            status_code=503,
        ) from exc
    jobs.set_rq_id(job_id, rq_id)
    VideoRepo(conn).set_status(job.video_id, VideoStatus.INDEXING)
    log.info("job re-enqueued (retry)", extra={"job_id": job_id, "video_id": job.video_id})
    return _job_or_404(conn, job_id)


def _dequeue(services: Services, rq_job_id: str | None) -> None:
    cancel = getattr(services.queue, "cancel", None)
    if not rq_job_id or cancel is None:
        return
    try:
        cancel(rq_job_id)
    except Exception as exc:  # noqa: BLE001 - queue may be down during cancellation
        log.warning("failed to remove %s from queue: %s", rq_job_id, exc)


def _cancel_queued(services: Services, conn: sqlite3.Connection, job: JobProgress) -> None:
    """Job still queued: no worker will run it; the API finishes it and publishes ``done``."""
    _dequeue(services, JobRepo(conn).get_row(job.job_id)["rq_job_id"])  # type: ignore[index]
    if job.kind == "index_video":  # a queued retry may have data from a previous attempt
        try:
            store = services.store
        except Exception as exc:  # noqa: BLE001 - Chroma outage must not block cancellation
            log.warning("chroma unavailable while cancelling %s: %s", job.job_id, exc)
            store = None
        discard_derived(
            services.settings, _NullStore() if store is None else store, conn, job.video_id
        )
        VideoRepo(conn).set_status(job.video_id, VideoStatus.FAILED)
    try:
        services.bus.publish(
            job.job_id,
            "done",
            {"job_id": job.job_id, "status": JobStatus.CANCELLED.value, "progress": job.progress},
        )
    except Exception as exc:  # noqa: BLE001 - bus failure does not undo cancellation
        log.warning("failed to publish cancellation for %s: %s", job.job_id, exc)


class _NullStore:
    def delete_video(self, _video_id: str) -> None:
        return None


@router.post("/jobs/{job_id}:cancel", response_model=JobProgress, status_code=202)
def cancel_job(
    job_id: str, conn: DbDep, services: Annotated[Services, Depends(get_services)]
) -> JobProgress:
    """Cancel a job. Terminal or non-cancellable: 202 with current state unchanged.

    ``queued``: removed from queue and finalized here. ``running`` (indexing): status becomes
    ``cancelled`` and the worker, checking between stages and inside ``ctx.progress``, stops,
    discards derived outputs, and publishes ``done``. The video becomes ``failed``.
    """
    job = _job_or_404(conn, job_id)
    control = JobControl(conn)
    if job.status is JobStatus.QUEUED and control.cancel(job_id, JobStatus.QUEUED):
        _cancel_queued(services, conn, job)
    elif (
        job.status in (JobStatus.QUEUED, JobStatus.RUNNING)
        and job.kind == "index_video"
        and control.cancel(job_id, JobStatus.RUNNING)
    ):
        VideoRepo(conn).set_status(job.video_id, VideoStatus.FAILED)
    else:
        return job
    log.info("job cancelled", extra={"job_id": job_id, "video_id": job.video_id})
    return _job_or_404(conn, job_id)
