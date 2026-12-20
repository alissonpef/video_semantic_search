"""Benchmarks de indexação e de busca (PRD RNF-01/03/06/07)."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.db.sqlite import open_database
from ctrlf.eval.metrics import percentile
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.primitives import new_job_id, new_video_id
from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask
from ctrlf.schemas.videos import VideoSource

MB = 1024 * 1024
EXCLUDED_FROM_RT = (Stage.DOWNLOAD.value,)  # RNF-01: o tempo de download não conta


class PeakRam:
    """Amostra o RSS do processo (e dos filhos) em uma thread e guarda o máximo."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._proc = psutil.Process()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        total = self._proc.memory_info().rss
        for child in self._proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                continue
        self.peak_bytes = max(self.peak_bytes, total)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakRam:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / MB


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def peak_vram_mb() -> float | None:
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated() / MB)


@dataclass
class IndexBench:
    metrics: dict[str, float]
    stage_seconds: dict[str, float]
    status: JobStatus

    def as_dict(self) -> dict[str, Any]:
        return {**self.metrics, "stage_seconds": self.stage_seconds, "status": self.status.value}


def _build_index_task(
    bench_settings: Settings, video_id: str, job_id: str, incoming: Path
) -> IndexVideoTask:
    if bench_settings.visual_fps is None:
        raise ValueError("Visual sampling rate must be configured")
    return IndexVideoTask(
        job_id=job_id,
        video_id=video_id,
        source=VideoSource.UPLOAD,
        source_ref=str(incoming),
        options=IndexOptions(
            profile=bench_settings.profile,
            visual_fps=bench_settings.visual_fps,
            asr_engine=bench_settings.asr_engine,
            use_youtube_captions=False,
            detect_track=False,
            chapters=False,
        ),
    )


def run_index_bench(
    settings: Settings,
    video: Path,
    *,
    runtime_factory: Callable[[Settings, Path], Runtime] | None = None,
    keep_dir: Path | None = None,
) -> IndexBench:
    """Indexa ``video`` num diretório temporário e devolve tempo, RAM, VRAM e armazenamento."""
    work = keep_dir or Path(tempfile.mkdtemp(prefix="ctrlf_bench_"))
    bench_settings = settings.model_copy(update={"data_dir": work, "sqlite_path": None})
    bench_settings.sqlite_path = work / "sqlite" / "ctrlf.db"
    try:
        conn = open_database(bench_settings.sqlite_path)
        rt = (runtime_factory or _default_runtime)(bench_settings, work)
        video_id, job_id = new_video_id(), new_job_id()
        bench_settings.incoming_dir.mkdir(parents=True, exist_ok=True)
        incoming = bench_settings.incoming_dir / f"{video_id}{video.suffix.lower()}"
        shutil.copy2(video, incoming)
        VideoRepo(conn).create(video_id, source=VideoSource.UPLOAD, sha256=video_id.ljust(64, "0"))
        task = _build_index_task(bench_settings, video_id, job_id, incoming)
        JobRepo(conn).create(job_id, video_id, "index_video", task.model_dump_json())
        started = time.perf_counter()
        with PeakRam() as ram:
            status = execute(rt, task, conn)
        wall = time.perf_counter() - started
        metrics_json = json.loads(JobRepo(conn).get_row(job_id)["metrics_json"] or "{}")  # type: ignore[index]
        stage_seconds: dict[str, float] = metrics_json.get("stage_seconds", {})
        row = VideoRepo(conn).get(video_id)
        counts = VideoRepo(conn).counts(video_id)
        conn.close()
        return IndexBench(
            metrics=_metrics(
                bench_settings,
                work,
                wall,
                float(row["duration_s"] or 0.0) if row else 0.0,
                stage_seconds,
                counts,
                ram.peak_mb,
            ),
            stage_seconds=stage_seconds,
            status=status,
        )
    finally:
        from ctrlf.index.chroma_store import close_client  # noqa: PLC0415

        if "rt" in locals():
            close_client(rt.store.client)
        if keep_dir is None:
            shutil.rmtree(work, ignore_errors=True)


def _metrics(  # noqa: PLR0913, PLR0917
    settings: Settings,
    work: Path,
    wall: float,
    duration: float,
    stage_seconds: dict[str, float],
    counts: dict[str, int],
    peak_ram_mb: float,
) -> dict[str, float]:
    index_s = sum(v for k, v in stage_seconds.items() if k not in EXCLUDED_FROM_RT)
    derived = (
        dir_size_bytes(settings.thumbs_dir)
        + dir_size_bytes(work / "chroma")
        + dir_size_bytes(work / "sqlite")
    )
    hours = duration / 3600.0 if duration else 0.0
    out = {
        "duration_s": round(duration, 3),
        "wall_s": round(wall, 3),
        "index_s": round(index_s, 3),
        "index_rt_factor": round(index_s / duration, 4) if duration else 0.0,
        "peak_ram_mb": round(peak_ram_mb, 1),
        "derived_mb": round(derived / MB, 3),
        "storage_mb_per_hour": round(derived / MB / hours, 1) if hours else 0.0,
        "n_frames": float(counts["n_frames"]),
        "n_scenes": float(counts["n_scenes"]),
    }
    visual_s = stage_seconds.get(Stage.VISUAL_EMBED.value, 0.0)
    if visual_s > 0:
        out["fps.visual_embed"] = round(counts["n_frames"] / visual_s, 2)
    if (vram := peak_vram_mb()) is not None:
        out["peak_vram_mb"] = round(vram, 1)
    return out


def _default_runtime(settings: Settings, work: Path) -> Runtime:
    import chromadb  # noqa: PLC0415

    from ctrlf.embed import get_image_embedder, get_speech_embedder  # noqa: PLC0415
    from ctrlf.index.chroma_store import ChromaStore  # noqa: PLC0415

    store = ChromaStore(
        chromadb.PersistentClient(path=str(work / "chroma")),
        get_image_embedder(settings).slug,
        get_speech_embedder(settings).slug,
    )
    return Runtime(settings, store, Models(settings))


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    return {
        "n": float(len(latencies_ms)),
        "p50_ms": round(percentile(latencies_ms, 50), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "max_ms": round(max(latencies_ms), 2),
    }


def time_calls(call: Callable[[int], object], n: int) -> list[float]:
    """Mede ``n`` chamadas (ms). ``call`` recebe o índice da chamada."""
    out = []
    for i in range(n):
        t0 = time.perf_counter()
        call(i)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


# ------------------------------------------------- visual_embed: torch vs onnx (E6)
def synthetic_frames(n: int, seed: int = 0) -> list[Any]:
    """Frames RGB 240x320 determinísticos (ruído + gradiente) para benchmarks sem vídeo."""
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 255, 320, dtype=np.float32)[None, :, None]
    frames = []
    for _ in range(n):
        noise = rng.integers(0, 256, (240, 320, 3)).astype(np.float32)
        frames.append(((noise + ramp * rng.random()) / 2).clip(0, 255).astype(np.uint8))
    return frames


def run_embed_bench(
    embedders: dict[str, Any], frames: Sequence[Any], *, warmup: int = 8, repeats: int = 1
) -> dict[str, float]:
    """Latência por imagem de cada runtime, paridade de cosseno e ``speedup_onnx_cpu``.

    ``embedders``: nome do runtime -> ``ImageEmbedder`` (ex.: ``{"torch": ..., "onnx": ...}``).
    A paridade compara cada runtime com o primeiro da lista (referência).
    """
    import numpy as np  # noqa: PLC0415

    out: dict[str, float] = {"n_frames": float(len(frames))}
    outputs: dict[str, Any] = {}
    for name, embedder in embedders.items():
        embedder.embed_images(list(frames[:warmup]))  # carga do modelo + aquecimento
        best = float("inf")
        for _ in range(max(repeats, 1)):
            t0 = time.perf_counter()
            outputs[name] = embedder.embed_images(list(frames))
            best = min(best, time.perf_counter() - t0)
        out[f"{name}.ms_per_image"] = round(best * 1000.0 / max(len(frames), 1), 3)
        out[f"{name}.images_per_s"] = round(len(frames) / best, 2) if best > 0 else 0.0
    names = list(embedders)
    ref = outputs[names[0]]
    for name in names[1:]:
        cos = np.sum(ref * outputs[name], axis=1)
        out[f"{name}.cos_mean"] = round(float(np.mean(cos)), 6)
        out[f"{name}.cos_min"] = round(float(np.min(cos)), 6)
    if {"torch", "onnx"} <= set(names):
        out["speedup_onnx_cpu"] = round(out["torch.ms_per_image"] / out["onnx.ms_per_image"], 3)
    return out
