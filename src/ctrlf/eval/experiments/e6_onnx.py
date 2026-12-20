"""E6 (PRD 6.3): PyTorch vs ONNX Runtime — latência/imagem, throughput, paridade de cosseno e ΔR@5.

Os embedders de cada runtime vêm da fábrica do serviço (``get_image_embedder`` /
``get_visual_text_embedder``) com um ``models.yaml`` cujo bloco ``visual`` tem ``runtime: torch``
ou ``runtime: onnx``. Se a fábrica não distinguir os runtimes (item 2.7 ausente), o experimento
é recusado em vez de comparar um modelo com ele mesmo.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ctrlf.config import Settings
from ctrlf.embed.base import ImageEmbedder, VisualTextEmbedder
from ctrlf.eval.experiments.harness import ExperimentResult, ExperimentUnavailable
from ctrlf.eval.experiments.lab import Lab, LabVideo, write_models_yaml
from ctrlf.eval.golden import GoldenQuery
from ctrlf.eval.metrics import evaluate, summarize

N_FRAMES = 256
RUNTIMES = ("torch", "onnx")
E6_COMMAND = (
    "uv run ctrlf models export --model siglip2 --out models/onnx/ && "
    "uv run ctrlf eval experiment e6 --golden configs/eval/golden/golden_v1.jsonl "
    "--videos configs/eval/golden/videos.csv --raw-dir data/raw --mlflow"
)


def spread_timestamps(durations: Sequence[float], n: int = N_FRAMES) -> list[tuple[int, float]]:
    """``n`` pares ``(índice do vídeo, t)`` distribuídos proporcionalmente à duração."""
    total = sum(durations)
    if total <= 0 or n <= 0:
        return []
    out: list[tuple[int, float]] = []
    step = total / n
    idx, acc = 0, 0.0  # início do vídeo ``idx`` no eixo concatenado
    for i in range(n):
        target = (i + 0.5) * step
        while idx < len(durations) - 1 and acc + durations[idx] <= target:
            acc += durations[idx]
            idx += 1
        out.append((idx, round(min(target - acc, durations[idx]), 3)))
    return out


def cosine_parity(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Cosseno linha a linha entre dois conjuntos de embeddings (já L2-normalizados ou não)."""
    if a.shape != b.shape:
        raise ValueError(f"formas diferentes: {a.shape} vs {b.shape}")
    na = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    nb = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    cos = np.sum(na * nb, axis=1)
    return {"cos_mean": round(float(cos.mean()), 6), "cos_min": round(float(cos.min()), 6)}


def time_embedding(
    embed: Callable[[Sequence[Any]], np.ndarray], items: Sequence[Any], warmup: int = 1
) -> tuple[np.ndarray, dict[str, float]]:
    """Embeda ``items`` (após ``warmup`` itens de aquecimento) e mede latência e throughput."""
    if warmup:
        embed(list(items[:warmup]))
    t0 = time.perf_counter()
    out = embed(list(items))
    seconds = max(time.perf_counter() - t0, 1e-9)
    return out, {
        "latency_ms_per_item": round(1000.0 * seconds / len(items), 3),
        "throughput_per_s": round(len(items) / seconds, 2),
    }


def read_frames(videos: Sequence[LabVideo], durations: Sequence[float], n: int = N_FRAMES):  # type: ignore[no-untyped-def]
    """Lê ``n`` frames RGB espalhados pelos vídeos (frames ilegíveis são pulados)."""
    from ctrlf.video.decode import VideoReader, bgr_to_rgb  # noqa: PLC0415

    wanted: dict[int, list[float]] = {}
    for idx, t in spread_timestamps(durations, n):
        wanted.setdefault(idx, []).append(t)
    frames: list[np.ndarray] = []
    for idx, times in sorted(wanted.items()):
        with VideoReader(videos[idx].path) as reader:
            frames += [bgr_to_rgb(f) for _, f in reader.frames_at(times) if f is not None]
    return frames


def runtime_settings(settings: Settings, runtime: str, work: Path) -> Settings:
    """Variante dos ``Settings`` com ``runtime`` nos blocos ``visual`` e ``detector``."""
    yaml_path = write_models_yaml(
        work / runtime / "models.yaml",
        settings.profile,
        {"visual": {"runtime": runtime}, "detector": {"runtime": runtime}},
        settings.models_yaml,
    )
    update: dict[str, Any] = {"models_yaml": yaml_path, "asr_engine": "none"}
    if "embed_runtime" in Settings.model_fields:  # EMBED_RUNTIME tem precedência sobre o yaml
        update["embed_runtime"] = runtime
    return settings.model_copy(update=update)


def detector_latency(
    settings_by_runtime: dict[str, Settings], frames_rgb: Sequence[np.ndarray]
) -> dict[str, Any]:
    """Latência do detector (RF-DETR-N) por runtime; vazio se a fábrica não distinguir."""
    from ctrlf.detect import get_detector  # noqa: PLC0415

    detectors = {r: get_detector(s) for r, s in settings_by_runtime.items()}
    kinds = {(type(d).__name__, getattr(d, "runtime", None)) for d in detectors.values()}
    if len(kinds) == 1:  # a mesma implementação nos dois lados: nada a comparar
        return {}
    bgr = [np.ascontiguousarray(f[:, :, ::-1]) for f in frames_rgb]
    out: dict[str, Any] = {}
    for runtime, det in detectors.items():
        _, timing = time_embedding(lambda fs, d=det: d.detect(fs, 0.4), bgr)  # type: ignore[misc]
        out[runtime] = timing
        det.unload()
    return out


EmbedderFactory = Callable[[Settings], tuple[ImageEmbedder, VisualTextEmbedder]]


def default_factory(settings: Settings) -> tuple[ImageEmbedder, VisualTextEmbedder]:
    from ctrlf.embed import get_image_embedder, get_visual_text_embedder  # noqa: PLC0415

    return get_image_embedder(settings), get_visual_text_embedder(settings)


def _measure_recall(
    per_runtime: dict[str, Settings],
    videos: Sequence[LabVideo],
    queries: Sequence[GoldenQuery],
    work: Path,
) -> dict[str, float]:
    recall: dict[str, float] = {}
    vq = [q for q in queries if q.type == "visual"]
    for runtime, s in per_runtime.items():
        lab = Lab(s, work / runtime / "lab")
        try:
            lab.index(videos)
            recall[runtime] = summarize([r.rank for r in evaluate(vq, lab.searcher("visual"))])[
                "recall@5"
            ]
        finally:
            lab.close()
    return recall


def run_e6(  # noqa: PLR0913
    settings: Settings,
    frames_rgb: Sequence[np.ndarray],
    queries: Sequence[GoldenQuery],
    work: Path,
    *,
    videos: Sequence[LabVideo] | None = None,
    factory: EmbedderFactory = default_factory,
    detect: bool = False,
) -> ExperimentResult:
    """Paridade e velocidade em ``frames_rgb`` (256 frames do golden); ΔR@5 se ``videos``."""
    if not frames_rgb:
        raise ExperimentUnavailable("sem frames do golden para medir", E6_COMMAND)
    per_runtime: dict[str, Settings] = {r: runtime_settings(settings, r, work) for r in RUNTIMES}
    embedders = {r: factory(s) for r, s in per_runtime.items()}
    if type(embedders["torch"][0]) is type(embedders["onnx"][0]):
        raise ExperimentUnavailable(
            "a fábrica de embedders devolve a mesma implementação para runtime torch e onnx "
            f"({type(embedders['torch'][0]).__name__}); exporte o ONNX e habilite "
            "embed/siglip_onnx.py (item 2.7)",
            E6_COMMAND,
        )
    texts = [q.query for q in queries if q.type == "visual"] or ["uma pessoa andando"]
    metrics: dict[str, Any] = {}
    img: dict[str, np.ndarray] = {}
    txt: dict[str, np.ndarray] = {}
    for runtime, (image, text) in embedders.items():
        img[runtime], img_timing = time_embedding(image.embed_images, frames_rgb)
        txt[runtime], txt_timing = time_embedding(text.embed_text, texts)
        metrics[runtime] = {"vision": img_timing, "text": txt_timing}
    metrics["parity_vision"] = cosine_parity(img["torch"], img["onnx"])
    metrics["parity_text"] = cosine_parity(txt["torch"], txt["onnx"])
    metrics["speedup_vision"] = round(
        metrics["torch"]["vision"]["latency_ms_per_item"]
        / max(metrics["onnx"]["vision"]["latency_ms_per_item"], 1e-9),
        3,
    )
    details: dict[str, Any] = {}
    if detect:
        if det := detector_latency(per_runtime, frames_rgb):
            metrics["detector"] = det
        else:
            details["detector"] = "fábrica do detector não distingue torch/onnx (pacote C)"
    if videos:
        recall = _measure_recall(per_runtime, videos, queries, work)
        metrics["recall@5"] = recall
        metrics["delta_recall@5"] = round(recall["onnx"] - recall["torch"], 4)
    return ExperimentResult(
        name="e6",
        params={
            "n_frames": len(frames_rgb),
            "n_texts": len(texts),
            "profile": settings.profile,
            "fake_models": settings.fake_models,
            **{f"{r}.impl": type(e[0]).__name__ for r, e in embedders.items()},
        },
        metrics=metrics,
        details=details,
    )
