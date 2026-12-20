"""faster-whisper com VAD (RF-10). Modelos baixados do HF na primeira execução."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

from ctrlf.asr.base import TranscriptSegment
from ctrlf.embed.hub import prefer_local

log = logging.getLogger(__name__)
BEAM_SIZE = 5


class FasterWhisperASR:
    requires_audio = True

    def __init__(self, model_name: str, compute_type: str, device: str = "cpu") -> None:
        self.model_name, self.compute_type, self.device = model_name, compute_type, device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            backend = import_module("faster_whisper")

            log.info(
                "carregando whisper %s (%s, %s)", self.model_name, self.device, self.compute_type
            )
            self._model = prefer_local(
                backend.WhisperModel,
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self, path: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[TranscriptSegment]:
        model = self._load()
        segments, info = model.transcribe(str(path), vad_filter=True, beam_size=BEAM_SIZE)
        total = float(getattr(info, "duration", 0.0) or 0.0)
        out: list[TranscriptSegment] = []
        for seg in segments:  # gerador: a decodificação acontece aqui
            text = seg.text.strip()
            if text:
                out.append(
                    TranscriptSegment(
                        t_start=float(seg.start),
                        t_end=float(seg.end),
                        text=text,
                        lang=getattr(info, "language", None),
                        avg_logprob=getattr(seg, "avg_logprob", None),
                    )
                )
            if on_progress and total > 0:
                on_progress(min(float(seg.end) / total, 1.0))
        if on_progress:
            on_progress(1.0)
        return out

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
