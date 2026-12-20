"""Estágio ``chapters`` (PRD 5.10/5.12) e execução do job ``chapters`` (regeneração, RF-21)."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from ctrlf.chapters.segment import SceneSpan, Speech, score_boundaries, segment
from ctrlf.chapters.summarize import ChapterInput, LabelResult, VLMChain, label_chapters
from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, MediaRepo, VideoRepo
from ctrlf.db.repo_chapters import ChapterRepo
from ctrlf.db.repo_job_control import JobControl
from ctrlf.errors import AppError
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.queue.progress import ProgressReporter
from ctrlf.schemas.jobs import JobError, JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode, scene_id
from ctrlf.schemas.tasks import ChaptersTask

if TYPE_CHECKING:
    from ctrlf.pipeline.stages import Models, Runtime, StageContext

log = logging.getLogger(__name__)

ChainFactory = Callable[[Settings, Sequence[str]], VLMChain | None]
Progress = Callable[[float, str | None], None]


def make_chain(settings: Settings, provider_chain: Sequence[str]) -> VLMChain | None:
    """Cadeia VLM restrita a ``provider_chain``; ``None`` se só resta ``none`` (heurístico)."""
    if not [p for p in provider_chain if p != "none"]:
        return None
    try:
        from ctrlf.vlm import get_vlm_chain  # noqa: PLC0415
    except ImportError:
        log.warning("ctrlf.vlm.get_vlm_chain indisponível; capítulos usarão o heurístico")
        return None
    scoped = settings.model_copy(update={"vlm_provider_chain": ",".join(provider_chain)})
    chain: VLMChain = get_vlm_chain(scoped)
    return chain


def scene_embeddings(
    store: ChromaStore, video_id: str, scenes: Sequence[SceneSpan]
) -> dict[int, np.ndarray]:
    """Embeddings das cenas (``scenes__*``). Um id por chamada: o ``get`` do Chroma não preserva
    a ordem dos ids pedidos e omite os ausentes."""
    out: dict[int, np.ndarray] = {}
    for s in scenes:
        emb = store.get_embeddings(store.scenes_name, [scene_id(video_id, s.idx)])
        if len(emb):
            out[s.idx] = emb[0]
    return out


def _chapter_text(speech: Sequence[Speech], t_start: float, t_end: float) -> str:
    """Fala cujo início cai no capítulo (cada segmento vai para um só capítulo)."""
    return " ".join(s.text for s in speech if t_start <= s.t_start < t_end).strip()


def generate_chapters(  # noqa: PLR0913, PLR0917
    conn: sqlite3.Connection,
    store: ChromaStore,
    models: Models,
    settings: Settings,
    video_id: str,
    provider_chain: Sequence[str],
    *,
    progress: Progress | None = None,
    chain_factory: ChainFactory | None = None,
) -> LabelResult:
    """Segmenta, rotula e grava os capítulos de ``video_id``."""

    def report(fraction: float, message: str | None = None) -> None:
        if progress is not None:
            progress(fraction, message)

    video = VideoRepo(conn).get(video_id)
    if video is None:
        raise AppError(ErrorCode.VIDEO_NOT_FOUND, f"Vídeo {video_id} não existe mais.")
    media = MediaRepo(conn)
    scenes = [SceneSpan(r["idx"], r["t_start"], r["t_end"]) for r in media.scenes(video_id)]
    duration = float(video["duration_s"] or (scenes[-1].t_end if scenes else 0.0))
    speech = [Speech(r["t_start"], r["t_end"], r["text"]) for r in media.transcript(video_id)]

    embedder = models.speech_embedder() if speech and len(scenes) > 1 else None
    try:
        boundaries = score_boundaries(
            scenes,
            scene_embeddings(store, video_id, scenes),
            speech,
            duration,
            (embedder.embed_passages) if embedder else None,
        )
    finally:
        if embedder is not None:
            embedder.unload()
    spans = segment(boundaries, duration)
    report(0.5, f"{len(spans)} capítulos")

    chapters_repo = ChapterRepo(conn)
    inputs = [
        ChapterInput(
            s,
            _chapter_text(speech, s.t_start, s.t_end if s.idx < len(spans) - 1 else float("inf")),
            chapters_repo.top_classes(video_id, s.t_start, s.t_end),
        )
        for s in spans
    ]
    chain = (chain_factory or make_chain)(settings, provider_chain)
    cloud_allowed = bool(video["cloud_vlm_allowed"]) and "gemini" in provider_chain
    result = label_chapters(inputs, chain, cloud_allowed=cloud_allowed)
    chapters_repo.replace(video_id, result.chapters)
    report(1.0, f"{len(result.chapters)} capítulos ({result.source})")
    log.info(
        "capítulos gerados: n=%d source=%s chamadas_llm=%d",
        len(result.chapters),
        result.source,
        result.llm_calls,
        extra={"video_id": video_id},
    )
    return result


def run_chapters(ctx: StageContext, chain_factory: ChainFactory | None = None) -> None:
    """Estágio do pipeline de indexação: usa ``VLM_PROVIDER_CHAIN`` do ambiente."""
    generate_chapters(
        ctx.conn,
        ctx.rt.store,
        ctx.rt.models,
        ctx.settings,
        ctx.video_id,
        ctx.settings.vlm_chain,
        progress=ctx.progress,
        chain_factory=chain_factory,
    )


def _finish_chapters_error(  # noqa: PLR0913, PLR0917
    jobs: JobRepo,
    control: JobControl,
    reporter: ProgressReporter,
    job_id: str,
    exc: Exception,
    extra: dict[str, str],
) -> JobStatus:
    if jobs.get_row(job_id) is None:
        reporter.finish(JobStatus.CANCELLED)
        return JobStatus.CANCELLED
    if isinstance(exc, AppError):
        error = JobError(code=exc.code, message=exc.message, stage=Stage.CHAPTERS)
    else:
        log.exception("falha ao gerar capítulos", extra=extra)
        error = JobError(
            code=ErrorCode.STAGE_FAILED,
            message=f"{type(exc).__name__}: {exc}",
            stage=Stage.CHAPTERS,
        )
    if not control.finish_running(job_id, JobStatus.FAILED, error):
        reporter.finish(JobStatus.CANCELLED)
        return JobStatus.CANCELLED
    reporter.finish(JobStatus.FAILED)
    log.error("job de capítulos falhou: %s", error.message, extra=extra)
    return JobStatus.FAILED


def execute_chapters(
    rt: Runtime,
    task: ChaptersTask,
    conn: sqlite3.Connection,
    chain_factory: ChainFactory | None = None,
) -> JobStatus:
    """Job ``chapters`` (regeneração). Nunca levanta: o desfecho fica em ``jobs``.

    As transições são condicionais (``JobControl``), como no executor da indexação: um job
    cancelado na fila (``POST /jobs/{id}:cancel``) que o worker já tinha retirado do RQ não
    volta a ``running`` nem tem o ``cancelled`` sobrescrito por ``succeeded``/``failed``.
    """
    jobs, control = JobRepo(conn), JobControl(conn)
    reporter = ProgressReporter(jobs, rt.bus, task.job_id, task.video_id, [Stage.CHAPTERS])
    extra = {"job_id": task.job_id, "video_id": task.video_id}
    if jobs.get_row(task.job_id) is None:  # vídeo excluído (cascade) antes de o job rodar
        reporter.finish(JobStatus.CANCELLED)
        return JobStatus.CANCELLED
    if not control.claim(task.job_id):  # cancelado enquanto estava na fila
        reporter.finish(JobStatus.CANCELLED)
        log.warning("job de capítulos cancelado antes de rodar", extra=extra)
        return JobStatus.CANCELLED
    started = time.perf_counter()
    try:
        reporter.begin_stage(Stage.CHAPTERS)
        generate_chapters(
            conn,
            rt.store,
            rt.models,
            rt.settings,
            task.video_id,
            task.provider_chain,
            progress=reporter.update,
            chain_factory=chain_factory,
        )
        elapsed = time.perf_counter() - started
        reporter.end_stage(Stage.CHAPTERS, elapsed)
    except Exception as exc:  # noqa: BLE001 - fronteira do job; erro vira JobStatus.FAILED
        return _finish_chapters_error(jobs, control, reporter, task.job_id, exc, extra)
    if not control.finish_running(task.job_id, JobStatus.SUCCEEDED):
        reporter.finish(JobStatus.CANCELLED)
        return JobStatus.CANCELLED
    reporter.finish(JobStatus.SUCCEEDED)
    log.info(
        "capítulos regenerados",
        extra={**extra, "stage": Stage.CHAPTERS.value, "elapsed_ms": round(elapsed * 1000, 1)},
    )
    return JobStatus.SUCCEEDED
