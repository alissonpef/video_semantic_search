"""ASR (transcrição de fala) e fábrica conforme o perfil/modo fake."""

from __future__ import annotations

from functools import lru_cache

from ctrlf.asr.base import ASR
from ctrlf.asr.fake import FakeASR
from ctrlf.config import Settings


@lru_cache(maxsize=2)
def _whisper(name: str, compute_type: str, device: str) -> ASR:
    from ctrlf.asr.faster_whisper_asr import FasterWhisperASR  # noqa: PLC0415

    return FasterWhisperASR(name, compute_type, device)


def get_asr(settings: Settings) -> ASR | None:
    """``None`` quando ``ASR_ENGINE=none`` (estágio de transcrição é pulado)."""
    if settings.asr_engine == "none":
        return None
    if settings.fake_models:
        return FakeASR()
    if not (settings.whisper_model and settings.whisper_compute):
        raise ValueError("Whisper model and compute type must be configured")
    device = "cpu" if settings.profile == "cpu" else "cuda"
    return _whisper(settings.whisper_model, settings.whisper_compute, device)
