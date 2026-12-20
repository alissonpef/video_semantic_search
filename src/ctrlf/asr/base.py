"""ASR contract."""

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
    requires_audio: bool  # False for fake: transcribes from a JSON even without an audio track

    def transcribe(
        self, path: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[TranscriptSegment]:
        """Transcribe the file; ``on_progress`` receives fractions in ``[0, 1]``."""
        ...

    def unload(self) -> None: ...
