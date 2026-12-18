"""Contrato do ASR."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class TranscriptSegment:
    t_start: float
    t_end: float
    text: str
    lang: str | None = None
    avg_logprob: float | None = None


@runtime_checkable
class ASR(Protocol):
    requires_audio: bool  # False no fake: transcreve de um JSON mesmo sem faixa de áudio

    def transcribe(
        self, path: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[TranscriptSegment]:
        """Transcreve o arquivo; ``on_progress`` recebe frações de 0 a 1."""
        ...

    def unload(self) -> None: ...
