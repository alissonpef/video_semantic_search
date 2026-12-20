"""Chapters: ``GET /videos/{id}/chapters`` and ``POST /videos/{id}/chapters:regenerate``."""

from __future__ import annotations

import logging
import sqlite3
from typing import Annotated, Any, cast, get_args

from fastapi import APIRouter, Body, Depends
from fastapi.responses import JSONResponse

from ctrlf.api.deps import get_db, get_services
from ctrlf.api.services import Services
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.db.repo_chapters import ChapterRepo
from ctrlf.errors import AppError
from ctrlf.schemas.chapters import (
    ChaptersResponse,
    ProviderName,
    RegenerateChaptersRequest,
    RegenerateChaptersResponse,
)
from ctrlf.schemas.jobs import JobError, JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode, new_job_id
from ctrlf.schemas.tasks import ChaptersTask
from ctrlf.schemas.videos import VideoStatus

log = logging.getLogger(__name__)
router = APIRouter(tags=["chapters"])

DbDep = Annotated[sqlite3.Connection, Depends(get_db)]
ServicesDep = Annotated[Services, Depends(get_services)]
_PROVIDERS = set(get_args(ProviderName))


def _ready_video(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row:
    row = VideoRepo(conn).get(video_id)
    if row is None:
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            f"Video {video_id} not found.",
            hint="List available videos via GET /videos.",
        )
    if row["status"] != VideoStatus.READY.value:
        raise AppError(
            ErrorCode.VIDEO_NOT_READY,
            f"Video {video_id} is not ready yet (status {row['status']}).",
            hint="Wait for indexing to finish (GET /jobs/{id}).",
        )
    return row


@router.get("/videos/{video_id}/chapters", response_model=ChaptersResponse)
def get_chapters(video_id: str, conn: DbDep) -> ChaptersResponse:
    _ready_video(conn, video_id)
    return ChaptersResponse(video_id=video_id, chapters=ChapterRepo(conn).list(video_id))


def default_provider_chain(chain: list[str]) -> list[ProviderName]:
    names = [cast(ProviderName, p) for p in chain if p in _PROVIDERS]
    return names or ["none"]


@router.post(
    "/videos/{video_id}/chapters:regenerate",
    response_model=RegenerateChaptersResponse,
    status_code=202,
)
def regenerate_chapters(
    video_id: str,
    conn: DbDep,
    services: ServicesDep,
    req: Annotated[RegenerateChaptersRequest | None, Body()] = None,
) -> JSONResponse:
    _ready_video(conn, video_id)
    chain = (req.provider_chain if req else None) or default_provider_chain(
        services.settings.vlm_chain
    )
    task = ChaptersTask(job_id=new_job_id(), video_id=video_id, provider_chain=chain)
    jobs = JobRepo(conn)
    jobs.create(task.job_id, video_id, "chapters", task.model_dump_json())
    try:
        jobs.set_rq_id(task.job_id, services.queue.enqueue_chapters(task))
    except Exception as exc:
        log.exception("failed to enqueue %s", task.job_id)
        error = JobError(
            code=ErrorCode.STAGE_FAILED, message="Queue unavailable.", stage=Stage.CHAPTERS
        )
        jobs.finish(task.job_id, JobStatus.FAILED, error=error)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "The chapters queue is unavailable.",
            hint="Check that Redis is running (GET /health) and try again.",
            status_code=503,
        ) from exc
    body: dict[str, Any] = RegenerateChaptersResponse(job_id=task.job_id).model_dump()
    return JSONResponse(body, status_code=202)
