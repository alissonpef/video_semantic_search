"""Estágio ``detect_track`` (PRD 5.10, RF-25): RF-DETR-N + ByteTrack a ``DETECT_FPS``.

Amostra o vídeo a ``Settings.detect_fps``, detecta (conf ``Settings.detect_conf``), rastreia com
uma instância de ``Tracker`` por vídeo e grava ``detections`` e ``tracks`` substituindo o que havia
(idempotente). O detector é descarregado ao fim do estágio (R-06: pico de VRAM = máximo por
estágio).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ctrlf.db.repo_tracks import DetectionRow, TrackRepo, TrackRow
from ctrlf.detect.base import Detector
from ctrlf.detect.tracking import TrackAggregator, TrackedDetection, Tracker
from ctrlf.video.decode import VideoReader

if TYPE_CHECKING:
    from ctrlf.pipeline.stages import StageContext

log = logging.getLogger(__name__)

DETECT_BATCH = 8


def sample_frames(
    path: Path, fps: float, duration_s: float | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Frames BGR a ``fps`` amostras/s, por decodificação sequencial (sem seek por amostra).

    O vídeo já é CFR (o ``probe`` normaliza VFR), então o instante do frame é ``índice / fps``.
    """
    step = 1.0 / fps
    next_t = 0.0
    with VideoReader(path) as reader:
        cap, video_fps = reader.cap, reader.fps
        idx = -1
        while cap.grab():
            idx += 1
            t = idx / video_fps if video_fps > 0 else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if duration_s is not None and t > duration_s:
                break
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                log.warning("frame ilegível em t=%.3f (detect_track)", t)
                continue
            while next_t <= t + 1e-6:
                next_t += step
            yield t, frame


def _batches(
    frames: Iterator[tuple[float, np.ndarray]], size: int
) -> Iterator[list[tuple[float, np.ndarray]]]:
    batch: list[tuple[float, np.ndarray]] = []
    for item in frames:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def _normalized(t: float, item: TrackedDetection, w: int, h: int) -> DetectionRow:
    d = item.det

    def clip(v: float, size: int) -> float:
        return min(max(v / size, 0.0), 1.0) if size else 0.0

    return DetectionRow(
        t_sec=t,
        track_id=item.track_id,
        cls=d.cls,
        conf=d.conf,
        x1=clip(d.x1, w),
        y1=clip(d.y1, h),
        x2=clip(d.x2, w),
        y2=clip(d.y2, h),
    )


def detect_and_track(
    detector: Detector,
    frames: Iterator[tuple[float, np.ndarray]],
    *,
    fps: float,
    conf: float,
    on_frame: Callable[[float], None] | None = None,
) -> tuple[list[TrackRow], list[DetectionRow]]:
    """Núcleo do estágio, sem banco: devolve as linhas de ``tracks`` e ``detections``."""
    tracker = Tracker(frame_rate=fps)
    tracker.reset()
    agg = TrackAggregator()
    rows: list[DetectionRow] = []
    for batch in _batches(frames, DETECT_BATCH):
        per_frame = detector.detect([f for _, f in batch], conf)
        for (t, frame), dets in zip(batch, per_frame, strict=True):
            tracked = tracker.update(dets, t)
            agg.add(t, tracked)
            h, w = frame.shape[:2]
            rows.extend(_normalized(t, item, w, h) for item in tracked)
            if on_frame is not None:
                on_frame(t)
    tracks = [
        TrackRow(
            track_id=s.track_id,
            cls=s.cls,
            t_start=round(s.t_start, 3),
            t_end=round(s.t_end, 3),
            n_obs=s.n_obs,
            best_conf=s.best_conf,
            best_frame_t=round(s.best_frame_t, 3),
        )
        for s in agg.summaries(tracker.spawn_times())
    ]
    return tracks, rows


def run_detect_track(ctx: StageContext) -> None:
    settings = ctx.settings
    if not (settings.detect_fps is not None):
        raise ValueError("Detection sampling rate must be configured")
    duration = float(ctx.video()["duration_s"] or 0.0)
    path = ctx.video_path()

    def on_frame(t: float) -> None:
        if duration > 0:
            ctx.progress(min(t / duration, 0.99), f"detecção {t:.0f}/{duration:.0f} s")

    detector = ctx.rt.models.detector()
    try:
        tracks, detections = detect_and_track(
            detector,
            sample_frames(path, settings.detect_fps, duration or None),
            fps=settings.detect_fps,
            conf=settings.detect_conf,
            on_frame=on_frame,
        )
    finally:
        detector.unload()  # R-06: estágios sequenciais com unload explícito
    TrackRepo(ctx.conn).replace(ctx.video_id, tracks, detections)
    classes = sorted({t.cls for t in tracks})
    log.info(
        "detect_track: %d tracks, %d detecções, classes=%s",
        len(tracks),
        len(detections),
        classes,
        extra={"video_id": ctx.video_id},
    )
    ctx.progress(1.0, f"{len(tracks)} tracks")
