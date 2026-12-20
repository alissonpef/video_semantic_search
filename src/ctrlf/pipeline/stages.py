"""Estágios do pipeline de indexação (PRD 5.10). Cada um lê o estado do banco e é idempotente."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ctrlf.asr import get_asr
from ctrlf.asr.base import ASR, TranscriptSegment
from ctrlf.asr.chunking import chunk_segments
from ctrlf.asr.youtube_subs import Captions, load_captions, subtitle_files
from ctrlf.config import Settings
from ctrlf.db.repo import FrameRow, JobRepo, MediaRepo, SceneRow, VideoRepo
from ctrlf.detect import get_detector
from ctrlf.detect.base import Detector
from ctrlf.embed import get_image_embedder, get_speech_embedder
from ctrlf.embed.base import ImageEmbedder, SpeechEmbedder, l2_normalize
from ctrlf.errors import AppError
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.ingest.probe import probe
from ctrlf.ingest.youtube import download_youtube
from ctrlf.queue.progress import EventBus, ProgressReporter
from ctrlf.schemas.jobs import Stage
from ctrlf.schemas.primitives import ErrorCode, frame_id, scene_id, seg_id
from ctrlf.schemas.tasks import IndexVideoTask
from ctrlf.schemas.videos import VideoSource, VideoStatus
from ctrlf.video.decode import VideoReader, bgr_to_rgb, normalize_to_cfr, save_thumbnail
from ctrlf.video.sampling import Sampler, dedup_mask, select_timestamps
from ctrlf.video.scenes import SceneSpan, detect_scenes

log = logging.getLogger(__name__)

EMBED_BATCH_CPU = 8
EMBED_BATCH_GPU = 32


class Models:
    """Acesso preguiçoso aos modelos (fakes em modo fake); descarregados por estágio."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def image_embedder(self) -> ImageEmbedder:
        return get_image_embedder(self.settings)

    def speech_embedder(self) -> SpeechEmbedder:
        device = "cpu" if self.settings.profile == "cpu" else "cuda"
        return get_speech_embedder(self.settings, device=device)

    def asr(self) -> ASR | None:
        return get_asr(self.settings)

    def detector(self) -> Detector:
        return get_detector(self.settings)


@dataclass
class Runtime:
    settings: Settings
    store: ChromaStore
    models: Models
    bus: EventBus | None = None
    sleep: Callable[[float], None] = time.sleep
    sampler: Sampler = select_timestamps


@dataclass
class StageContext:
    rt: Runtime
    task: IndexVideoTask
    conn: sqlite3.Connection
    reporter: ProgressReporter

    def __post_init__(self) -> None:
        self.videos = VideoRepo(self.conn)
        self.jobs = JobRepo(self.conn)
        self.media = MediaRepo(self.conn)

    @property
    def settings(self) -> Settings:
        return self.rt.settings

    @property
    def video_id(self) -> str:
        return self.task.video_id

    def video(self) -> sqlite3.Row:
        row = self.videos.get(self.video_id)
        if row is None:
            raise AppError(ErrorCode.VIDEO_NOT_FOUND, f"Vídeo {self.video_id} não existe mais.")
        return row

    def video_path(self) -> Path:
        path = self.video()["file_path"]
        if not path or not Path(path).exists():
            raise AppError(
                ErrorCode.STAGE_FAILED,
                "Arquivo de vídeo ausente; o estágio de download precisa ser refeito.",
            )
        return Path(path)

    def progress(self, fraction: float, message: str | None = None) -> None:
        self.reporter.update(fraction, message)


def active_stages(task: IndexVideoTask) -> list[Stage]:
    stages = [Stage.DOWNLOAD, Stage.PROBE, Stage.SCENES, Stage.FRAMES, Stage.VISUAL_EMBED]
    if task.options.asr_engine != "none" or _wants_youtube_captions(task):  # RF-19
        stages += [Stage.TRANSCRIBE, Stage.SPEECH_INDEX]
    if task.options.detect_track:
        stages.append(Stage.DETECT_TRACK)
    if task.options.chapters:
        stages.append(Stage.CHAPTERS)
    stages.append(Stage.FINALIZE)
    return stages


# ---------------------------------------------------------------- download
def run_download(ctx: StageContext) -> None:
    dest_dir = ctx.settings.videos_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    if ctx.task.source is VideoSource.YOUTUBE:
        result = download_youtube(
            ctx.task.source_ref,
            dest_dir,
            ctx.video_id,
            ctx.settings,
            on_progress=ctx.progress,
            sleep=ctx.rt.sleep,
        )
        ctx.videos.update_fields(
            ctx.video_id, file_path=str(result.path), title=ctx.video()["title"] or result.title
        )
        return
    src = Path(ctx.task.source_ref)
    current = ctx.video()["file_path"]
    if current and Path(current).exists() and Path(current).parent == dest_dir:
        return  # já movido (retomada)
    if not src.exists():
        raise AppError(ErrorCode.STAGE_FAILED, f"Arquivo de origem ausente: {src.name}.")
    target = dest_dir / f"{ctx.video_id}{src.suffix.lower() or '.mp4'}"
    try:
        if src.parent == ctx.settings.incoming_dir:
            shutil.move(str(src), target)
        else:
            shutil.copy2(src, target)
    except OSError as exc:
        raise AppError(ErrorCode.STAGE_FAILED, f"Falha ao gravar o vídeo: {exc}") from exc
    ctx.videos.update_fields(ctx.video_id, file_path=str(target))
    ctx.progress(1.0, "arquivo movido")


# ------------------------------------------------------------------- probe
def run_probe(ctx: StageContext) -> None:
    path = ctx.video_path()
    info = probe(path)
    limit_s = ctx.settings.max_video_minutes * 60
    if info.duration_s > limit_s:
        raise AppError(
            ErrorCode.DURATION_EXCEEDED,
            f"O vídeo tem {info.duration_s / 60:.1f} min;"
            f" o limite é {ctx.settings.max_video_minutes} min.",
        )
    if info.is_vfr and info.fps:  # R-13: seek do OpenCV só é confiável em CFR
        ctx.progress(0.3, "normalizando VFR → CFR")
        normalized = path.with_name(f"{path.stem}.cfr.mp4")
        normalize_to_cfr(path, normalized, info.fps)
        final = path.with_suffix(".mp4")
        path.unlink(missing_ok=True)
        normalized.replace(final)
        ctx.videos.update_fields(ctx.video_id, file_path=str(final))
        info = probe(final)
    ctx.videos.update_probe(
        ctx.video_id,
        duration_s=info.duration_s,
        fps=info.fps,
        width=info.width,
        height=info.height,
        has_audio=info.has_audio,
    )


# ------------------------------------------------------------------ scenes
def run_scenes(ctx: StageContext) -> None:
    duration = ctx.video()["duration_s"]
    spans = detect_scenes(ctx.video_path(), duration)
    ctx.media.replace_scenes(ctx.video_id, [SceneRow(s.idx, s.t_start, s.t_end) for s in spans])
    ctx.progress(1.0, f"{len(spans)} cenas")


# ------------------------------------------------------------------ frames
def run_frames(ctx: StageContext) -> None:
    video = ctx.video()
    spans = [SceneSpan(r["idx"], r["t_start"], r["t_end"]) for r in ctx.media.scenes(ctx.video_id)]
    samples = ctx.rt.sampler(spans, video["duration_s"], ctx.task.options.visual_fps)
    thumbs = ctx.settings.thumbs_dir / ctx.video_id
    if thumbs.exists():
        shutil.rmtree(thumbs)  # reexecução: recomeça limpo
    rows: list[FrameRow] = []
    with VideoReader(ctx.video_path()) as reader:
        for i, sample in enumerate(samples, 1):
            frame = reader.read_at(sample.t_sec)
            if frame is None:
                log.warning(
                    "frame ilegível em t=%.3f", sample.t_sec, extra={"video_id": ctx.video_id}
                )
                continue
            fid = frame_id(ctx.video_id, sample.t_sec)
            rel = f"{ctx.video_id}/{fid}.jpg"
            save_thumbnail(frame, ctx.settings.thumbs_dir / rel)
            rows.append(FrameRow(fid, sample.t_sec, sample.scene_idx, sample.source, rel))
            ctx.progress(i / len(samples), f"frames {i}/{len(samples)}")
    if not rows:
        raise AppError(ErrorCode.STAGE_FAILED, "Nenhum frame pôde ser decodificado do vídeo.")
    ctx.media.replace_frames(ctx.video_id, rows)
    keyframes: dict[int, str] = {}
    for row in rows:
        if row.source == "scene_key" and row.scene_idx is not None:
            keyframes.setdefault(row.scene_idx, row.id)
    for scene_idx, keyframe_id in keyframes.items():
        ctx.media.set_scene_keyframe(ctx.video_id, scene_idx, keyframe_id)


# ------------------------------------------------------------ visual_embed
def _load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise AppError(ErrorCode.STAGE_FAILED, f"Thumbnail ilegível: {path.name}.")
    return bgr_to_rgb(img)


def run_visual_embed(ctx: StageContext) -> None:
    rows = ctx.media.frames(ctx.video_id)
    embedder = ctx.rt.models.image_embedder()
    batch = EMBED_BATCH_GPU if ctx.settings.profile != "cpu" else EMBED_BATCH_CPU
    try:
        chunks = []
        for start in range(0, len(rows), batch):
            part = rows[start : start + batch]
            frames = [_load_rgb(ctx.settings.thumbs_dir / r["thumb_path"]) for r in part]
            chunks.append(embedder.embed_images(frames))
            ctx.progress((start + len(part)) / len(rows), f"frames {start + len(part)}/{len(rows)}")
        embs = np.concatenate(chunks)
        keep = dedup_mask(embs, [r["source"] for r in rows], ctx.settings.frame_dedup_cos)
        slug, revision = embedder.slug, embedder.revision
    finally:
        embedder.unload()  # gpu: o pico de VRAM é o máximo entre estágios, não a soma

    kept = [(r, e) for r, e, k in zip(rows, embs, keep, strict=True) if k]
    dropped = [r for r, k in zip(rows, keep, strict=True) if not k]
    store = ctx.rt.store
    if dropped:
        store.delete_ids(store.visual_name, [r["id"] for r in dropped])
        ctx.media.delete_frames([r["id"] for r in dropped])
        for r in dropped:
            (ctx.settings.thumbs_dir / r["thumb_path"]).unlink(missing_ok=True)
    store.upsert_frames(
        [r["id"] for r, _ in kept],
        np.stack([e for _, e in kept]),
        [
            {
                "video_id": ctx.video_id,
                "t_sec": float(r["t_sec"]),
                "scene_idx": int(r["scene_idx"]),
                "source": r["source"],
                "model_rev": revision,
            }
            for r, _ in kept
        ],
    )
    ctx.media.mark_frames_embedded([r["id"] for r, _ in kept])
    _index_scenes(ctx, kept, store)
    log.info("slug=%s frames=%d descartados=%d", slug, len(kept), len(dropped))


def _index_scenes(
    ctx: StageContext, kept: list[tuple[sqlite3.Row, np.ndarray]], store: ChromaStore
) -> None:
    """Embedding da cena = média L2-normalizada dos frames mantidos da cena (PRD 5.8)."""
    ids, embs, metas = [], [], []
    scenes = ctx.media.scenes(ctx.video_id)
    embeddings_by_scene: dict[int, list[np.ndarray]] = {}
    timestamps_by_frame: dict[str, float] = {}
    for frame, embedding in kept:
        if frame["scene_idx"] is not None:
            embeddings_by_scene.setdefault(frame["scene_idx"], []).append(embedding)
        timestamps_by_frame.setdefault(frame["id"], frame["t_sec"])
    for scene in scenes:
        members = embeddings_by_scene.get(scene["idx"])
        if not members:
            continue
        key = scene["keyframe_id"] or ""
        ids.append(scene_id(ctx.video_id, scene["idx"]))
        embs.append(l2_normalize(np.mean(members, axis=0, keepdims=True))[0])
        t_best = timestamps_by_frame.get(key, scene["t_start"])
        metas.append(
            {
                "video_id": ctx.video_id,
                "scene_idx": int(scene["idx"]),
                "t_start": float(scene["t_start"]),
                "t_end": float(scene["t_end"]),
                "t_best": float(t_best),
                "keyframe_id": key,
            }
        )
    if ids:
        store.upsert_scenes(ids, np.stack(embs), metas)


# -------------------------------------------------------------- transcribe
def _wants_youtube_captions(task: IndexVideoTask) -> bool:
    return task.source is VideoSource.YOUTUBE and task.options.use_youtube_captions


def _write_transcript(ctx: StageContext, segments: list[Any], source: str) -> None:
    ctx.media.replace_transcript(
        ctx.video_id,
        [
            {
                "t_start": s.t_start,
                "t_end": s.t_end,
                "text": s.text,
                "lang": s.lang,
                "avg_logprob": s.avg_logprob,
            }
            for s in segments
        ],
        source,
    )
    ctx.progress(1.0, f"{len(segments)} segmentos ({source})")


def run_transcribe(ctx: StageContext) -> None:
    """RF-19: legenda manual do YouTube tem precedência e pula o ASR; a automática só entra
    quando o ASR está desligado ou falha (ver docs/adr/, RF-19)."""
    from ctrlf.pipeline.cancel import JobCancelled  # noqa: PLC0415

    captions = Captions()
    if _wants_youtube_captions(ctx.task):
        captions = load_captions(
            subtitle_files(ctx.settings.videos_dir, ctx.video_id), ctx.video_id
        )
    if captions.manual is not None:
        _write_transcript(ctx, captions.manual.segments, "yt_manual")
        return
    asr = None if ctx.task.options.asr_engine == "none" else ctx.rt.models.asr()
    if asr is None:
        if captions.auto is not None:
            _write_transcript(ctx, captions.auto.segments, "yt_auto")
            return
        ctx.progress(1.0, "asr desativado")
        return
    if not ctx.video()["has_audio"] and asr.requires_audio:
        ctx.media.replace_transcript(ctx.video_id, [], "asr")
        ctx.progress(1.0, "no audio")
        return
    try:
        segments = asr.transcribe(ctx.video_path(), ctx.progress)
    except JobCancelled:
        raise
    except Exception:
        if captions.auto is None:
            raise
        log.warning("ASR falhou; usando a legenda automática do YouTube", exc_info=True)
        _write_transcript(ctx, captions.auto.segments, "yt_auto")
        return
    finally:
        asr.unload()
    _write_transcript(ctx, segments, "asr")


# ------------------------------------------------------------ speech_index
def run_speech_index(ctx: StageContext) -> None:
    rows = ctx.media.transcript(ctx.video_id)
    store = ctx.rt.store
    store.delete_ids(store.speech_name, [r["id"] for r in ctx.media.speech_windows(ctx.video_id)])
    windows = chunk_segments(
        [TranscriptSegment(r["t_start"], r["t_end"], r["text"], r["lang"]) for r in rows]
    )
    ctx.media.replace_speech_windows(
        ctx.video_id,
        [
            {
                "id": seg_id(ctx.video_id, w.idx),
                "t_start": w.t_start,
                "t_end": w.t_end,
                "text": w.text,
            }
            for w in windows
        ],
    )
    if not windows:
        ctx.progress(1.0, "sem fala")
        return
    embedder = ctx.rt.models.speech_embedder()
    try:
        embs = embedder.embed_passages([w.text for w in windows])
    finally:
        embedder.unload()
    lang = next((r["lang"] for r in rows if r["lang"]), "")
    source = rows[0]["source"]
    store.upsert_speech(
        [seg_id(ctx.video_id, w.idx) for w in windows],
        embs,
        [
            {
                "video_id": ctx.video_id,
                "t_start": float(w.t_start),
                "t_end": float(w.t_end),
                "lang": lang,
                "source": source,
            }
            for w in windows
        ],
        [w.text for w in windows],
    )
    ctx.progress(1.0, f"{len(windows)} janelas")


# ---------------------------------------------------------------- finalize
def run_finalize(ctx: StageContext) -> None:
    ctx.videos.set_status(ctx.video_id, VideoStatus.READY)


def run_detect_track(ctx: StageContext) -> None:
    """Implementado em ``ctrlf.pipeline.stage_detect`` (importação tardia: dependências pesadas)."""
    from ctrlf.pipeline.stage_detect import run_detect_track as impl  # noqa: PLC0415

    impl(ctx)


def run_chapters(ctx: StageContext) -> None:
    """Implementado em ``ctrlf.pipeline.stage_chapters``."""
    from ctrlf.pipeline.stage_chapters import run_chapters as impl  # noqa: PLC0415

    impl(ctx)


STAGE_RUNNERS: dict[Stage, Callable[[StageContext], Any]] = {
    Stage.DOWNLOAD: run_download,
    Stage.PROBE: run_probe,
    Stage.SCENES: run_scenes,
    Stage.FRAMES: run_frames,
    Stage.VISUAL_EMBED: run_visual_embed,
    Stage.TRANSCRIBE: run_transcribe,
    Stage.SPEECH_INDEX: run_speech_index,
    Stage.DETECT_TRACK: run_detect_track,
    Stage.CHAPTERS: run_chapters,
    Stage.FINALIZE: run_finalize,
}
