"""E9 (PRD 6.3): identificação zero-shot só vs zero-shot + VLM, via HTTP contra a API.

Para cada clique de ``data/eval/crops_gt.jsonl`` (``video_key, t, x, y, label_pt``) chama
``POST /identify`` com o ``provider`` da variante e mede top-1 (``final_label_pt``), top-5
(``candidates``), ECE (10 bins sobre ``confidence``) e latência p50/p95.

``provider=none`` é o zero-shot puro; ``ollama`` usa o modelo configurado na API
(``OLLAMA_VLM_MODEL``: rode uma vez com ``qwen3-vl:2b`` e outra com ``qwen3-vl:4b``, passando
``--vlm-model-tag``); ``gemini`` só roda com opt-in explícito (``--allow-gemini``).
"""

from __future__ import annotations

import json
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ctrlf.eval.experiments.harness import ExperimentResult, ExperimentUnavailable
from ctrlf.eval.experiments.http import video_map
from ctrlf.eval.metrics import expected_calibration_error, percentile

PROVIDERS = ("none", "ollama", "gemini")
E9_COMMAND = (
    "uv run ctrlf eval experiment e9 --crops data/eval/crops_gt.jsonl "
    "--providers none,ollama --vlm-model-tag qwen3-vl:2b --mlflow"
)


@dataclass(frozen=True)
class CropGT:
    video_key: str
    t: float
    x: float
    y: float
    label_pt: str


def load_crops(path: Path) -> list[CropGT]:
    if not path.exists():
        raise ExperimentUnavailable(f"anotações ausentes: {path} (100 cliques)", E9_COMMAND)
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            out.append(
                CropGT(
                    str(row["video_key"]),
                    float(row["t"]),
                    float(row["x"]),
                    float(row["y"]),
                    str(row["label_pt"]),
                )
            )
    return out


def normalize_label(text: str) -> str:
    """Minúsculas, sem acentos e espaços colapsados (``"Xícara "`` == ``"xicara"``)."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    return " ".join("".join(c for c in decomposed if unicodedata.category(c) != "Mn").split())


@dataclass
class CropOutcome:
    top1: bool
    top5: bool
    confidence: float
    latency_ms: float


def score_response(gt: CropGT, body: Mapping[str, Any], latency_ms: float) -> CropOutcome:
    want = normalize_label(gt.label_pt)
    final = normalize_label(str(body.get("final_label_pt", "")))
    cands = [normalize_label(str(c.get("label_pt", ""))) for c in body.get("candidates", [])[:5]]
    return CropOutcome(
        top1=final == want,
        top5=final == want or want in cands,
        confidence=float(body.get("confidence", 0.0)),
        latency_ms=latency_ms,
    )


def summarize_outcomes(outcomes: Sequence[CropOutcome]) -> dict[str, float]:
    if not outcomes:
        return {"n": 0.0}
    n = len(outcomes)
    lat = [o.latency_ms for o in outcomes]
    return {
        "top1": round(sum(o.top1 for o in outcomes) / n, 4),
        "top5": round(sum(o.top5 for o in outcomes) / n, 4),
        "ece": round(
            expected_calibration_error(
                [o.confidence for o in outcomes], [o.top1 for o in outcomes]
            ),
            4,
        ),
        "latency_p50_ms": round(percentile(lat, 50), 1),
        "latency_p95_ms": round(percentile(lat, 95), 1),
        "n": float(n),
    }


def run_e9(  # noqa: PLR0913
    client: httpx.Client,
    crops: Sequence[CropGT],
    providers: Sequence[str],
    *,
    allow_gemini: bool = False,
    vlm_model_tag: str = "",
    timeout_s: float = 120.0,
) -> ExperimentResult:
    for p in providers:
        if p not in PROVIDERS:
            raise ValueError(f"provider inválido: {p!r}")
    if "gemini" in providers and not allow_gemini:
        raise ExperimentUnavailable(
            "provider gemini exige opt-in explícito (--allow-gemini; usa cota da sua chave)"
        )
    if not crops:
        raise ExperimentUnavailable("crops_gt vazio", E9_COMMAND)
    key_to_id = {key: vid for vid, key in video_map(client).items()}
    missing = sorted({c.video_key for c in crops} - set(key_to_id))
    if missing:
        raise ExperimentUnavailable(f"vídeos do crops_gt não indexados: {missing}", E9_COMMAND)
    metrics: dict[str, Any] = {}
    errors: dict[str, int] = {}
    for provider in providers:
        outcomes: list[CropOutcome] = []
        errors[provider] = 0
        for crop in crops:
            body = {
                "video_id": key_to_id[crop.video_key],
                "t": crop.t,
                "x": crop.x,
                "y": crop.y,
                "provider": provider,
                "top_k": 5,
            }
            t0 = time.perf_counter()
            res = client.post("/identify", json=body, timeout=timeout_s)
            latency = (time.perf_counter() - t0) * 1000.0
            http_not_found = 404
            http_ok = 200
            if (
                res.status_code == http_not_found
                and "detail" in res.text
                and "Not Found" in res.text
            ):
                raise ExperimentUnavailable("a API não expõe POST /identify (item 2.4)")
            if res.status_code != http_ok:  # erro conta como erro de identificação (não some do n)
                errors[provider] += 1
                outcomes.append(CropOutcome(False, False, 0.0, latency))
                continue
            outcomes.append(score_response(crop, res.json(), latency))
        metrics[provider] = summarize_outcomes(outcomes)
    return ExperimentResult(
        name="e9",
        params={
            "providers": ",".join(providers),
            "vlm_model_tag": vlm_model_tag,
            "n_crops": len(crops),
        },
        metrics=metrics,
        details={"http_errors": errors},
    )
