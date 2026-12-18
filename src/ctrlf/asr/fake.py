"""ASR fake: devolve um transcript JSON fixo (``tests/fixtures/transcript.json`` por padrão)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ctrlf.asr.base import TranscriptSegment

DEFAULT_TRANSCRIPT = Path(__file__).with_name("fake_transcript.json")


class FakeASR:
    requires_audio = False

    def __init__(self, transcript_path: Path | None = None) -> None:
        self.transcript_path = transcript_path or DEFAULT_TRANSCRIPT

    def transcribe(
        self, _path: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[TranscriptSegment]:
        raw = json.loads(self.transcript_path.read_text(encoding="utf-8"))
        segments = [TranscriptSegment(**item) for item in raw]
        if on_progress:
            on_progress(1.0)
        return segments

    def unload(self) -> None:
        return None
