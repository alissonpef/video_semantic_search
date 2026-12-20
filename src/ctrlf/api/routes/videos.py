"""Ingestão (upload/YouTube) e consulta de vídeos (PRD 5.7)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from ctrlf.api.deps import get_db, get_services, get_settings
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, MediaRepo, VideoRepo
from ctrlf.errors import AppError
from ctrlf.ingest.files import remove_video_files
from ctrlf.ingest.upload import store_stream, suffix_of, validate_media
from ctrlf.ingest.youtube import parse_youtube_url
from ctrlf.schemas.jobs import JobStatus
from ctrlf.schemas.primitives import ErrorCode, new_job_id, new_video_id
from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask
from ctrlf.schemas.videos import (
    IngestResponse,
    UploadOptions,
    VideoOut,
    VideoSource,
    VideoStatus,
    YouTubeIngestRequest,
)

log = logging.getLogger(__name__)
router = APIRouter(tags=["videos"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
ServicesDep = Annotated[Services, Depends(get_services)]
DbDep = Annotated[sqlite3.Connection, Depends(get_db)]

MEDIA_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska"}


def index_options(settings: Settings, *, use_youtube_captions: bool = False) -> IndexOptions:
    if not (settings.visual_fps is not None):
        raise ValueError("Visual sampling rate must be configured")
    return IndexOptions(
        profile=settings.profile,
        visual_fps=settings.visual_fps,
        asr_engine=settings.asr_engine,
        use_youtube_captions=use_youtube_captions,
        detect_track=settings.index_detect_track,
        chapters=settings.index_chapters,
    )


def _ingest_response(video_id: str, job_id: str | None, *, deduplicated: bool) -> IngestResponse:
    if job_id:
        return IngestResponse(
            video_id=video_id,
            job_id=job_id,
            deduplicated=deduplicated,
            status_url=f"/jobs/{job_id}",
            events_url=f"/jobs/{job_id}/events",
        )
    return IngestResponse(
        video_id=video_id,
        job_id=None,
        deduplicated=deduplicated,
        status_url=f"/videos/{video_id}",
        events_url="",
    )


def _existing_response(conn: sqlite3.Connection, row: sqlite3.Row) -> JSONResponse:
    """Vídeo já conhecido: devolve o job em andamento (se houver) em vez de reindexar."""
    job_id = None
    if row["status"] != VideoStatus.READY.value:
        latest = JobRepo(conn).latest_for_video(row["id"])
        if latest and latest["status"] in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
            job_id = latest["id"]
        elif latest and row["status"] == VideoStatus.FAILED.value:
            # Vídeo que falhou: status_url aponta o último job (failed => POST {status_url}:retry;
            # cancelled => DELETE /videos/{id} e reenvio). job_id segue null (D-ADR-15).
            body = _ingest_response(row["id"], None, deduplicated=True).model_copy(
                update={"status_url": f"/jobs/{latest['id']}"}
            )
            headers = {}
            if latest["status"] == JobStatus.FAILED.value:
                headers["Link"] = f'</jobs/{latest["id"]}:retry>; rel="retry"'
            return JSONResponse(body.model_dump(), status_code=200, headers=headers)
    body = _ingest_response(row["id"], job_id, deduplicated=True)
    return JSONResponse(body.model_dump(), status_code=200)


def _enqueue(
    services: Services,
    conn: sqlite3.Connection,
    task: IndexVideoTask,
    cleanup: list[Path],
) -> None:
    """Cria o job e enfileira; se a fila falhar, desfaz tudo e responde 503."""
    jobs, videos = JobRepo(conn), VideoRepo(conn)
    jobs.create(task.job_id, task.video_id, "index_video", task.model_dump_json())
    try:
        jobs.set_rq_id(task.job_id, services.queue.enqueue_index(task))
    except Exception as exc:
        log.exception("falha ao enfileirar %s", task.job_id)
        videos.delete(task.video_id)  # cascade remove o job
        for path in cleanup:
            path.unlink(missing_ok=True)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "A fila de indexação está indisponível.",
            hint="Verifique se o Redis está no ar (GET /health) e tente novamente.",
            status_code=503,
        ) from exc


def _parse_options(raw: str) -> UploadOptions:
    try:
        return UploadOptions.model_validate_json(raw or "{}")
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"options inválido: {exc.errors()}") from exc


@router.post("/videos/upload", response_model=IngestResponse, status_code=202)
def upload_video(
    settings: SettingsDep,
    services: ServicesDep,
    conn: DbDep,
    file: Annotated[UploadFile, File()],
    options: Annotated[str, Form()] = "{}",
) -> JSONResponse:
    opts = _parse_options(options)
    suffix = suffix_of(file.filename)  # 415 antes de gravar qualquer byte
    stored = store_stream(file.file, settings.incoming_dir, suffix, settings.max_upload_mb << 20)
    videos = VideoRepo(conn)
    try:
        if existing := videos.get_by_sha256(stored.sha256):
            stored.path.unlink(missing_ok=True)
            return _existing_response(conn, existing)
        validate_media(stored.path, settings.max_video_minutes)
    except BaseException:
        stored.path.unlink(missing_ok=True)
        raise
    video_id, job_id = new_video_id(), new_job_id()
    final = settings.incoming_dir / f"{video_id}{suffix}"
    stored.path.replace(final)
    title = opts.title or Path(file.filename or "").stem or None
    try:
        videos.create(
            video_id,
            source=VideoSource.UPLOAD,
            source_ref=Path(
                file.filename or final.name
            ).name,  # nome original, não o caminho interno
            sha256=stored.sha256,
            title=title,
            license=opts.license,
            cloud_vlm_allowed=opts.cloud_vlm_allowed,
        )
    except sqlite3.IntegrityError:  # upload concorrente do mesmo arquivo
        final.unlink(missing_ok=True)
        existing = videos.get_by_sha256(stored.sha256)
        if existing is None:
            raise
        return _existing_response(conn, existing)
    task = IndexVideoTask(
        job_id=job_id,
        video_id=video_id,
        source=VideoSource.UPLOAD,
        source_ref=str(final),
        options=index_options(settings),
    )
    _enqueue(services, conn, task, [final])
    body = _ingest_response(video_id, job_id, deduplicated=False)
    return JSONResponse(body.model_dump(), status_code=202)


@router.post("/videos/youtube", response_model=IngestResponse, status_code=202)
def ingest_youtube(
    req: YouTubeIngestRequest, settings: SettingsDep, services: ServicesDep, conn: DbDep
) -> JSONResponse:
    if not settings.enable_youtube_ingest:
        raise AppError(
            ErrorCode.YOUTUBE_DISABLED,
            "A ingestão por URL do YouTube está desativada.",
            hint="Envie o arquivo .mp4 via upload, ou defina ENABLE_YOUTUBE_INGEST=true.",
        )
    url = str(req.url)
    youtube_id = parse_youtube_url(url)
    videos = VideoRepo(conn)
    if existing := videos.get_by_youtube_id(youtube_id):
        return _existing_response(conn, existing)
    video_id, job_id = new_video_id(), new_job_id()
    try:
        videos.create(
            video_id,
            source=VideoSource.YOUTUBE,
            source_ref=url,
            youtube_id=youtube_id,
            title=req.title,
            cloud_vlm_allowed=req.cloud_vlm_allowed,
        )
    except sqlite3.IntegrityError:
        existing = videos.get_by_youtube_id(youtube_id)
        if existing is None:
            raise
        return _existing_response(conn, existing)
    task = IndexVideoTask(
        job_id=job_id,
        video_id=video_id,
        source=VideoSource.YOUTUBE,
        source_ref=url,
        options=index_options(settings, use_youtube_captions=req.use_youtube_captions),
    )
    _enqueue(services, conn, task, [])
    body = _ingest_response(video_id, job_id, deduplicated=False)
    return JSONResponse(body.model_dump(), status_code=202)


def _video_or_404(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row:
    row = VideoRepo(conn).get(video_id)
    if row is None:
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            f"Vídeo {video_id} não encontrado.",
            hint="Liste os vídeos disponíveis em GET /videos.",
        )
    return row


@router.get("/videos", response_model=list[VideoOut])
def list_videos(conn: DbDep, status: VideoStatus | None = None) -> list[VideoOut]:
    repo = VideoRepo(conn)
    return [repo.to_out(r) for r in repo.list(status)]


@router.get("/videos/{video_id}", response_model=VideoOut)
def get_video(video_id: str, conn: DbDep) -> VideoOut:
    return VideoRepo(conn).to_out(_video_or_404(conn, video_id))


@router.get("/videos/{video_id}/stream")
def stream_video(video_id: str, conn: DbDep) -> FileResponse:
    """FileResponse implementa HTTP Range (206) e ETag/Last-Modified."""
    row = _video_or_404(conn, video_id)
    path = Path(row["file_path"]) if row["file_path"] else None
    if path is None or not path.exists():
        raise AppError(
            ErrorCode.VIDEO_NOT_READY,
            "O arquivo de vídeo ainda não está disponível.",
            hint="Aguarde o término do download/indexação (GET /jobs/{id}).",
        )
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(), "video/mp4"))


@router.delete("/videos/{video_id}")
def delete_video(
    video_id: str, settings: SettingsDep, services: ServicesDep, conn: DbDep
) -> dict[str, bool]:
    row = _video_or_404(conn, video_id)
    try:
        services.store.delete_video(video_id)
    except Exception as exc:
        log.exception("falha ao remover embeddings de %s", video_id)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "O índice vetorial está indisponível; nada foi removido.",
            hint="Verifique o Chroma (GET /health) e tente novamente.",
            status_code=503,
        ) from exc
    if row["file_path"]:
        Path(row["file_path"]).unlink(missing_ok=True)
    remove_video_files(settings, video_id)  # legendas, .part, incoming/, miniaturas, recortes
    # Indexação em curso: o worker detecta a remoção ao fim do estágio e limpa o que gravou.
    VideoRepo(conn).delete(video_id)
    return {"deleted": True}


@router.get("/videos/{video_id}/scenes")
def video_scenes(video_id: str, conn: DbDep) -> list[dict[str, Any]]:
    _video_or_404(conn, video_id)
    return [
        {
            "idx": r["idx"],
            "t_start": r["t_start"],
            "t_end": r["t_end"],
            "thumbnail_url": f"/frames/{r['keyframe_id']}.jpg" if r["keyframe_id"] else None,
        }
        for r in MediaRepo(conn).scenes(video_id)
    ]


@router.get("/videos/{video_id}/transcript")
def video_transcript(video_id: str, conn: DbDep) -> list[dict[str, Any]]:
    _video_or_404(conn, video_id)
    return [
        {"t_start": r["t_start"], "t_end": r["t_end"], "text": r["text"], "source": r["source"]}
        for r in MediaRepo(conn).transcript(video_id)
    ]
