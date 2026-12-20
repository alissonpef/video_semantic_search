"""E4 (visual model) and E5 (sampling strategy) on the ``visual`` golden set (PRD 6.3).

Each variant reindexes the golden library in an isolated ``Lab`` (visual stages only:
``ASR_ENGINE=none``) and measures R@1/5/10 and MRR@10 in ``visual`` mode, plus cost (frames,
time per frame, storage).
"""

from __future__ import annotations

import bisect
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ctrlf.config import Settings, models_for_profile
from ctrlf.eval.experiments.harness import ExperimentResult, ExperimentUnavailable
from ctrlf.eval.experiments.lab import Lab, LabVideo, Sampler, write_models_yaml
from ctrlf.eval.golden import GoldenQuery
from ctrlf.eval.metrics import evaluate, summarize
from ctrlf.video.sampling import END_MARGIN_S, Sample, select_timestamps
from ctrlf.video.scenes import SceneSpan

log = logging.getLogger(__name__)

E4_ALT_MODEL = "google/siglip-base-patch16-256-multilingual"
E4_COMMAND = (
    "uv run ctrlf eval experiment e4 --golden configs/eval/golden/golden_v1.jsonl "
    "--videos configs/eval/golden/videos.csv --raw-dir data/raw --mlflow"
)
E5_COMMAND = E4_COMMAND.replace(" e4 ", " e5 ")


def visual_queries(queries: Sequence[GoldenQuery]) -> list[GoldenQuery]:
    out = [q for q in queries if q.type == "visual"]
    if not out:
        raise ExperimentUnavailable("golden set has no visual queries", E4_COMMAND)
    return out


# ---------- sampling strategies (E5) ----------
def _scene_of(scenes: Sequence[SceneSpan], t: float) -> int:
    starts = [s.t_start for s in scenes]
    return scenes[max(bisect.bisect_right(starts, t) - 1, 0)].idx


def uniform_sampler(fps: float) -> Sampler:
    """Uniform grid ``k/fps`` only (no scene keyframes)."""

    def sample(scenes: list[SceneSpan], duration_s: float, _visual_fps: float) -> list[Sample]:
        limit = max(duration_s - END_MARGIN_S, 0.0)
        out, k = [], 0
        while (t := round(k / fps, 3)) <= limit:
            out.append(Sample(t, "uniform", _scene_of(scenes, t)))
            k += 1
        return out

    return sample


def scene_key_sampler() -> Sampler:
    """Middle frame of each scene only."""

    def sample(scenes: list[SceneSpan], duration_s: float, _visual_fps: float) -> list[Sample]:
        limit = max(duration_s - END_MARGIN_S, 0.0)
        by_ms: dict[int, Sample] = {}
        for scene in scenes:
            t = round(min(scene.t_mid, limit), 3)
            by_ms[round(t * 1000)] = Sample(t, "scene_key", scene.idx)
        return [by_ms[ms] for ms in sorted(by_ms)]

    return sample


def hybrid_sampler(fps: float) -> Sampler:
    """Service default (RF-08): scene keyframes U uniform grid."""

    def sample(scenes: list[SceneSpan], duration_s: float, _visual_fps: float) -> list[Sample]:
        return select_timestamps(scenes, duration_s, fps)

    return sample


def e5_variants(default_fps: float) -> dict[str, Sampler]:
    return {
        "uniform_0.5fps": uniform_sampler(0.5),
        "uniform_1fps": uniform_sampler(1.0),
        "scene_keyframes": scene_key_sampler(),
        f"hybrid_{default_fps:g}fps": hybrid_sampler(default_fps),
    }


# ---------- execution ----------
def _visual_settings(settings: Settings, **update: Any) -> Settings:
    return settings.model_copy(update={"asr_engine": "none", **update})


def _measure(  # noqa: PLR0913, PLR0917
    settings: Settings,
    work: Path,
    videos: Sequence[LabVideo],
    queries: Sequence[GoldenQuery],
    sampler: Sampler | None = None,
    lab_factory: Callable[[Settings, Path], Lab] = Lab,
) -> dict[str, float]:
    lab = lab_factory(settings, work)
    try:
        stats = lab.index(videos, sampler=sampler)
        summary = summarize([r.rank for r in evaluate(queries, lab.searcher("visual"))])
    finally:
        lab.close()
    return {**summary, **stats.as_dict()}


def run_e4(
    settings: Settings,
    videos: Sequence[LabVideo],
    queries: Sequence[GoldenQuery],
    work: Path,
    *,
    variants: Mapping[str, Mapping[str, Any]] | None = None,
) -> ExperimentResult:
    """``variants``: name -> overrides for the ``visual`` block of models.yaml."""
    vq = visual_queries(queries)
    base = models_for_profile(settings.profile, settings.models_yaml)["visual"]
    variants = variants or {
        "siglip2-base-patch16-224": {},
        "siglip-base-patch16-256-multilingual": {"hf_id": E4_ALT_MODEL, "revision": "main"},
    }
    metrics: dict[str, Any] = {}
    params: dict[str, Any] = {"fake_models": settings.fake_models, "profile": settings.profile}
    for name, override in variants.items():
        yaml_path = write_models_yaml(
            work / name / "models.yaml",
            settings.profile,
            {"visual": override},
            settings.models_yaml,
        )
        spec = {**base, **override}
        params[f"{name}.hf_id"] = spec["hf_id"]
        params[f"{name}.revision"] = spec.get("revision", "")
        # both models on PyTorch (only SigLIP 2 has an ONNX export): fair comparison
        torch_only = {"embed_runtime": "torch"} if "embed_runtime" in Settings.model_fields else {}
        s = _visual_settings(settings, models_yaml=yaml_path, **torch_only)
        metrics[name] = _measure(s, work / name / "lab", videos, vq)
    return ExperimentResult(name="e4", params=params, metrics=metrics)


def run_e5(
    settings: Settings,
    videos: Sequence[LabVideo],
    queries: Sequence[GoldenQuery],
    work: Path,
    *,
    variants: Mapping[str, Sampler] | None = None,
) -> ExperimentResult:
    vq = visual_queries(queries)
    if not (settings.visual_fps is not None):
        raise ValueError("Visual sampling rate must be configured")
    variants = variants or e5_variants(settings.visual_fps)
    metrics = {
        name: _measure(_visual_settings(settings), work / name, videos, vq, sampler)
        for name, sampler in variants.items()
    }
    return ExperimentResult(
        name="e5",
        params={
            "fake_models": settings.fake_models,
            "profile": settings.profile,
            "variants": ",".join(variants),
            "frame_dedup_cos": settings.frame_dedup_cos,
        },
        metrics=metrics,
    )
