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
            f"Job {job_id} não encontrado.",
            hint="O job_id vem da resposta de POST /videos/upload.",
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


# Retry e cancelamento (RF-26/27)
def _conflict(message: str, hint: str) -> AppError:
    # O enum ErrorCode do PRD não tem código de conflito de job; segue o padrão do D-ADR-07.6.
    return AppError(ErrorCode.STAGE_FAILED, message, hint=hint, status_code=409)


@router.post("/jobs/{job_id}:retry", response_model=JobProgress, status_code=202)
def retry_job(
    job_id: str, conn: DbDep, services: Annotated[Services, Depends(get_services)]
) -> JobProgress:
    """Reenfileira o job com ``resume=true``; estágios em ``stages_done`` não rodam de novo."""
    job = _job_or_404(conn, job_id)
    if job.status is not JobStatus.FAILED or job.kind != "index_video":
        raise _conflict(
            f"Só jobs de indexação com status failed podem ser retentados"
            f" (job {job_id}: {job.kind}, {job.status.value}).",
            hint="Veja GET /jobs/{id}; capítulos: POST /videos/{id}/chapters:regenerate.",
        )
    jobs, control = JobRepo(conn), JobControl(conn)
    old_payload = jobs.payload(job_id)
    task = IndexVideoTask.model_validate_json(old_payload).model_copy(update={"resume": True})
    if not control.requeue_failed(job_id, task.model_dump_json()):
        raise _conflict(f"O job {job_id} mudou de estado.", hint="Consulte GET /jobs/{id}.")
    try:
        rq_id = services.queue.enqueue_index(task)  # novo id no RQ a cada tentativa
    except Exception as exc:
        log.exception("falha ao reenfileirar %s", job_id)
        control.restore_failed(job_id, job.error, old_payload)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "A fila de indexação está indisponível.",
            hint="Verifique se o Redis está no ar (GET /health) e tente novamente.",
            status_code=503,
        ) from exc
    jobs.set_rq_id(job_id, rq_id)
    VideoRepo(conn).set_status(job.video_id, VideoStatus.INDEXING)
    log.info("job reenfileirado (retry)", extra={"job_id": job_id, "video_id": job.video_id})
    return _job_or_404(conn, job_id)


def _dequeue(services: Services, rq_job_id: str | None) -> None:
    cancel = getattr(services.queue, "cancel", None)
    if not rq_job_id or cancel is None:
        return
    try:
        cancel(rq_job_id)
    except Exception as exc:  # noqa: BLE001 - fila pode estar fora durante cancelamento
        log.warning("falha ao remover %s da fila: %s", rq_job_id, exc)


def _cancel_queued(services: Services, conn: sqlite3.Connection, job: JobProgress) -> None:
    """Job ainda na fila: nenhum worker vai rodá-lo; a API encerra tudo e publica ``done``."""
    _dequeue(services, JobRepo(conn).get_row(job.job_id)["rq_job_id"])  # type: ignore[index]
    if job.kind == "index_video":  # um retry na fila tem dados da tentativa anterior
        try:
            store = services.store
        except Exception as exc:  # noqa: BLE001 - Chroma fora não impede cancelar job
            log.warning("chroma indisponível ao cancelar %s: %s", job.job_id, exc)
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
    except Exception as exc:  # noqa: BLE001 - falha no bus não desfaz o cancelamento
        log.warning("falha ao publicar cancelamento de %s: %s", job.job_id, exc)


class _NullStore:
    def delete_video(self, _video_id: str) -> None:
        return None


@router.post("/jobs/{job_id}:cancel", response_model=JobProgress, status_code=202)
def cancel_job(
    job_id: str, conn: DbDep, services: Annotated[Services, Depends(get_services)]
) -> JobProgress:
    """Cancela o job (RF-27). Terminal ou não cancelável: 202 com o estado atual, sem mudança.

    ``queued``: sai da fila e termina aqui. ``running`` (indexação): o status vira ``cancelled``
    e o worker, que confere esse status entre estágios e em ``ctx.progress``, para, descarta o
    que gravou e publica ``done``. O vídeo fica ``failed`` (D-ADR-15).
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
    log.info("job cancelado", extra={"job_id": job_id, "video_id": job.video_id})
    return _job_or_404(conn, job_id)
