"""E7 (PRD 6.3): WER e tempo do ASR em 5 min de PT-BR com transcrição manual.

Variantes: whisper ``small`` int8 (CPU), ``turbo`` int8_float16 (GPU, pulada sem CUDA) e, se
houver, legendas manuais do YouTube (arquivo ``.vtt``) como "hipótese" de referência de custo
zero. WER = ``jiwer.wer`` sobre texto normalizado (minúsculas, sem pontuação).
"""

from __future__ import annotations

import html
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ctrlf.asr.base import ASR
from ctrlf.eval.experiments.harness import ExperimentResult, ExperimentUnavailable
from ctrlf.eval.metrics import normalize_transcript, word_error_rate

log = logging.getLogger(__name__)

E7_COMMAND = (
    "uv run ctrlf eval experiment e7 --audio data/raw/<trecho_5min_ptbr>.mp4 "
    "--ref data/eval/asr_ref_ptbr.txt [--vtt data/raw/<legenda_manual>.pt.vtt] --mlflow"
)


@dataclass(frozen=True)
class WhisperVariant:
    name: str
    model: str
    compute_type: str
    device: str


WHISPER_VARIANTS = (
    WhisperVariant("small-int8-cpu", "small", "int8", "cpu"),
    WhisperVariant("turbo-int8_float16-gpu", "turbo", "int8_float16", "cuda"),
)

_TIMING = re.compile(r"-->")
_TAG = re.compile(r"<[^>]+>")


def vtt_text(text: str) -> str:
    """Texto corrido de um WebVTT: sem cabeçalho, tempos, tags e linhas repetidas consecutivas."""
    lines: list[str] = []
    in_header = True
    for raw in text.splitlines():
        line = raw.strip()
        if in_header:
            if not line:
                in_header = False
            continue
        if not line or _TIMING.search(line) or line.isdigit() or line.startswith("NOTE"):
            continue
        clean = html.unescape(_TAG.sub("", line)).strip()
        if clean and (not lines or lines[-1] != clean):
            lines.append(clean)
    return " ".join(lines)


def cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return False
    return bool(torch.cuda.is_available())


AsrFactory = Callable[[WhisperVariant], ASR]


def whisper_factory(variant: WhisperVariant) -> ASR:
    from ctrlf.asr.faster_whisper_asr import FasterWhisperASR  # noqa: PLC0415

    return FasterWhisperASR(variant.model, variant.compute_type, variant.device)


def media_duration(path: Path) -> float:
    """Duração pelo ``format`` do ffprobe (aceita áudio puro, ao contrário de ``ingest.probe``)."""

    ffprobe = shutil.which("ffprobe") or "ffprobe"
    out = subprocess.run(  # noqa: S603
        [ffprobe, "-v", "error", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def run_e7(  # noqa: PLR0913
    audio: Path,
    reference: str,
    *,
    vtt: Path | None = None,
    variants: Sequence[WhisperVariant] = WHISPER_VARIANTS,
    factory: AsrFactory = whisper_factory,
    has_cuda: Callable[[], bool] = cuda_available,
    duration: Callable[[Path], float] = media_duration,
) -> ExperimentResult:
    if not audio.exists():
        raise ExperimentUnavailable(f"áudio/vídeo ausente: {audio}", E7_COMMAND)
    if not normalize_transcript(reference):
        raise ExperimentUnavailable("transcrição manual de referência vazia", E7_COMMAND)
    dur = duration(audio)
    metrics: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for variant in variants:
        if variant.device.startswith("cuda") and not has_cuda():
            skipped[variant.name] = "sem GPU CUDA (PENDENTE usuário: rodar numa máquina com GPU)"
            continue
        asr = factory(variant)
        t0 = time.perf_counter()
        segments = asr.transcribe(audio)
        seconds = time.perf_counter() - t0
        asr.unload()
        hyp = " ".join(s.text for s in segments)
        metrics[variant.name] = {
            "wer": round(word_error_rate(reference, hyp), 4),
            "seconds": round(seconds, 2),
            "rt_factor": round(seconds / dur, 4) if dur else 0.0,
        }
    if vtt is not None:
        if not vtt.exists():
            raise ExperimentUnavailable(f"legenda ausente: {vtt}", E7_COMMAND)
        hyp = vtt_text(vtt.read_text(encoding="utf-8-sig"))
        metrics["youtube-manual"] = {"wer": round(word_error_rate(reference, hyp), 4)}
    if not metrics:
        raise ExperimentUnavailable("nenhuma variante pôde rodar: " + "; ".join(skipped.values()))
    return ExperimentResult(
        name="e7",
        params={
            "audio": audio.name,
            "duration_s": round(dur, 2),
            "variants": ",".join(v.name for v in variants),
            "vtt": vtt.name if vtt else "",
        },
        metrics=metrics,
        details={"skipped": skipped},
    )
