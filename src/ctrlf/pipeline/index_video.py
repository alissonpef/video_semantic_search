"""Executor idempotente do pipeline: itera os estágios, pula os já feitos e registra erros.

Cancelamento (RF-27) é cooperativo: o executor confere o status do job no SQLite antes de cada
estágio e, com throttle, a cada ``ctx.progress`` dentro dos laços longos (``CancelToken``).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from typing import Any

from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.db.repo_job_control import JobControl
from ctrlf.errors import AppError
from ctrlf.ingest.files import remove_video_files
from ctrlf.pipeline.cancel import CancelToken, JobCancelled, discard_derived
from ctrlf.pipeline.stages import (
    STAGE_RUNNERS,
    Runtime,
    StageContext,
    active_stages,
)
from ctrlf.queue.progress import ProgressReporter
from ctrlf.schemas.jobs import JobError, JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.tasks import IndexVideoTask
from ctrlf.schemas.videos import VideoStatus

log = logging.getLogger(__name__)
FAIL_AT_STAGE_ENV = "CTRLF_FAIL_AT_STAGE"  # injeção de falha para testes de retry (A2.8)


class InjectedFailure(RuntimeError):
    """Falha injetada por ``CTRLF_FAIL_AT_STAGE`` (somente testes)."""


def _error_for(exc: Exception, stage: Stage) -> JobError:
    if isinstance(exc, AppError):
        # JobError não tem campo `hint`: a dica acionável segue anexada à mensagem (A1.8).
        message = f"{exc.message} {exc.hint}" if exc.hint else exc.message
        return JobError(code=exc.code, message=message, stage=stage)
    log.exception("falha inesperada no estágio %s", stage.value)
    return JobError(
        code=ErrorCode.STAGE_FAILED, message=f"{type(exc).__name__}: {exc}", stage=stage
    )


def _abandon(rt: Runtime, task: IndexVideoTask, reporter: ProgressReporter) -> JobStatus:
    """O vídeo foi excluído (``DELETE``) durante a indexação; o job sumiu junto (cascade).

    Desfaz o que os estágios gravaram depois da exclusão (embeddings, miniaturas, arquivo
    movido) para não deixar hits fantasmas na busca, e encerra sem tocar no SQLite.
    """
    extra = {"job_id": task.job_id, "video_id": task.video_id}
    try:
        rt.store.delete_video(task.video_id)
    except Exception:
        log.exception("falha ao limpar embeddings de vídeo excluído", extra=extra)
    remove_video_files(rt.settings, task.video_id)
    reporter.finish(JobStatus.CANCELLED)
    log.warning("vídeo excluído durante a indexação; job abandonado", extra=extra)
    return JobStatus.CANCELLED


class CancellableReporter(ProgressReporter):
    """``ctx.progress`` (laços longos dos estágios) também verifica o cancelamento."""

    def __init__(self, *args: Any, token: CancelToken, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.token = token

    def update(self, stage_progress: float, message: str | None = None) -> None:
        self.token.raise_if_cancelled()
        super().update(stage_progress, message)


def _cancelled(
    rt: Runtime, task: IndexVideoTask, conn: sqlite3.Connection, reporter: ProgressReporter
) -> JobStatus:
    """O job foi cancelado (``POST /jobs/{id}:cancel``): descarta o que gravou e encerra.

    O status ``cancelled`` já foi gravado pela API; o vídeo fica ``failed`` (D-ADR-15).
    """
    discard_derived(rt.settings, rt.store, conn, task.video_id)
    VideoRepo(conn).set_status(task.video_id, VideoStatus.FAILED)
    reporter.finish(JobStatus.CANCELLED)
    log.warning("job cancelado", extra={"job_id": task.job_id, "video_id": task.video_id})
    return JobStatus.CANCELLED


def _run_stage(
    ctx: StageContext,
    token: CancelToken,
    reporter: CancellableReporter,
    stage: Stage,
    fail_at: str | None,
) -> float:
    runner = STAGE_RUNNERS.get(stage)
    started = time.perf_counter()
    token.raise_if_cancelled(force=True)
    reporter.begin_stage(stage)
    if runner is None:
        raise AppError(ErrorCode.STAGE_FAILED, f"Estágio {stage.value} não implementado.")
    if fail_at == stage.value:
        raise InjectedFailure(f"falha injetada em {stage.value}")
    runner(ctx)
    return time.perf_counter() - started


def _handle_stage_error(  # noqa: PLR0913, PLR0917
    rt: Runtime,
    task: IndexVideoTask,
    conn: sqlite3.Connection,
    reporter: CancellableReporter,
    stage: Stage,
    exc: Exception,
) -> JobStatus:
    videos, jobs, control = VideoRepo(conn), JobRepo(conn), JobControl(conn)
    if videos.get(task.video_id) is None:
        return _abandon(rt, task, reporter)
    if isinstance(exc, JobCancelled) or control.is_cancelled(task.job_id):
        return _cancelled(rt, task, conn, reporter)
    error = _error_for(exc, stage)
    jobs.set_progress(
        task.job_id,
        stage=stage,
        stage_progress=0.0,
        progress=reporter.current_progress(),
        message=error.message,
    )
    if not control.finish_running(task.job_id, JobStatus.FAILED, error):
        return _cancelled(rt, task, conn, reporter)  # cancelado durante a falha
    videos.set_status(task.video_id, VideoStatus.FAILED)
    reporter.finish(JobStatus.FAILED)
    log.exception(
        "job falhou: %s",
        error.message,
        extra={"job_id": task.job_id, "video_id": task.video_id, "stage": stage.value},
    )
    return JobStatus.FAILED


def execute(
    rt: Runtime, task: IndexVideoTask, conn: sqlite3.Connection, fail_at: str | None = None
) -> JobStatus:
    """Executa (ou retoma) a indexação. Nunca levanta: o resultado fica em ``jobs``."""
    jobs, videos, control = JobRepo(conn), VideoRepo(conn), JobControl(conn)
    fail_at = fail_at if fail_at is not None else os.environ.get(FAIL_AT_STAGE_ENV)
    stages = active_stages(task)
    done = jobs.stages_done(task.job_id) if task.resume else []
    reporter = CancellableReporter(
        jobs, rt.bus, task.job_id, task.video_id, stages, done, token=CancelToken(conn, task.job_id)
    )
    ctx = StageContext(rt, task, conn, reporter)
    if videos.get(task.video_id) is None:
        return _abandon(rt, task, reporter)
    if not control.claim(task.job_id):  # cancelado enquanto estava na fila
        return _cancelled(rt, task, conn, reporter)
    videos.set_status(task.video_id, VideoStatus.INDEXING)
    extra = {"job_id": task.job_id, "video_id": task.video_id}
    for stage in stages:
        if stage in done:
            log.info(
                "estágio %s já concluído; pulando",
                stage.value,
                extra={**extra, "stage": stage.value},
            )
            continue
        try:
            elapsed = _run_stage(ctx, CancelToken(conn, task.job_id), reporter, stage, fail_at)
        except Exception as exc:  # noqa: BLE001 - fronteira do job; erro vira JobStatus.FAILED
            return _handle_stage_error(rt, task, conn, reporter, stage, exc)
        if videos.get(task.video_id) is None:  # DELETE chegou durante o estágio
            return _abandon(rt, task, reporter)
        reporter.end_stage(stage, elapsed)
        log.info(
            "estágio concluído",
            extra={**extra, "stage": stage.value, "elapsed_ms": round(elapsed * 1000, 1)},
        )
    if not control.finish_running(task.job_id, JobStatus.SUCCEEDED):
        return _cancelled(rt, task, conn, reporter)  # cancelado durante o último estágio
    _record_rt_factor(jobs, videos, task.job_id, task.video_id)
    reporter.finish(JobStatus.SUCCEEDED)
    return JobStatus.SUCCEEDED


def _record_rt_factor(jobs: JobRepo, videos: VideoRepo, job_id: str, video_id: str) -> None:
    """Grava ``index_rt_factor`` (tempo de indexação sem ``download`` / duração, RNF-01)."""

    video = videos.get(video_id)
    row = jobs.get_row(job_id)
    if video is None or row is None:
        return
    duration = float(video["duration_s"] or 0.0)
    if duration <= 0:
        return
    try:
        stage_seconds = json.loads(row["metrics_json"] or "{}").get("stage_seconds", {})
    except json.JSONDecodeError:
        return
    if not isinstance(stage_seconds, dict) or not stage_seconds:
        return
    index_s = sum(
        float(val) for stage_name, val in stage_seconds.items() if stage_name != Stage.DOWNLOAD
    )
    jobs.merge_metrics(job_id, {"index_rt_factor": round(index_s / duration, 4)})
