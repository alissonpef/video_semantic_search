"""E4 (modelo visual) e E5 (estratégia de amostragem) sobre o golden ``visual`` (PRD 6.3).

Cada variante reindexa a biblioteca do golden numa ``Lab`` própria (só estágios visuais:
``ASR_ENGINE=none``) e mede R@1/5/10 e MRR@10 no modo ``visual``, além de custo (frames,
tempo por frame, armazenamento).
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
        raise ExperimentUnavailable("o golden não tem queries do tipo visual", E4_COMMAND)
    return out


# ---------- estratégias de amostragem (E5) ----------
def _scene_of(scenes: Sequence[SceneSpan], t: float) -> int:
    starts = [s.t_start for s in scenes]
    return scenes[max(bisect.bisect_right(starts, t) - 1, 0)].idx


def uniform_sampler(fps: float) -> Sampler:
    """Só a grade uniforme ``k/fps`` (sem keyframes de cena)."""

    def sample(scenes: list[SceneSpan], duration_s: float, _visual_fps: float) -> list[Sample]:
        limit = max(duration_s - END_MARGIN_S, 0.0)
        out, k = [], 0
        while (t := round(k / fps, 3)) <= limit:
            out.append(Sample(t, "uniform", _scene_of(scenes, t)))
            k += 1
        return out

    return sample


def scene_key_sampler() -> Sampler:
    """Só o frame do meio de cada cena."""

    def sample(scenes: list[SceneSpan], duration_s: float, _visual_fps: float) -> list[Sample]:
        limit = max(duration_s - END_MARGIN_S, 0.0)
        by_ms: dict[int, Sample] = {}
        for scene in scenes:
            t = round(min(scene.t_mid, limit), 3)
            by_ms[round(t * 1000)] = Sample(t, "scene_key", scene.idx)
        return [by_ms[ms] for ms in sorted(by_ms)]

    return sample


def hybrid_sampler(fps: float) -> Sampler:
    """Padrão do serviço (RF-08): keyframes de cena U grade uniforme."""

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


# ---------- execução ----------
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
    """``variants``: nome -> overrides do bloco ``visual`` do models.yaml (hf_id, revision...)."""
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
        # os dois modelos em PyTorch (só há ONNX exportado do SigLIP 2): comparação justa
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
