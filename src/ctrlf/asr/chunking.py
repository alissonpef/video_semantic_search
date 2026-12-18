"""Janelas de ~30 s a partir dos segmentos do ASR, com sobreposição de 1 segmento (RF-11)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ctrlf.asr.base import TranscriptSegment

MAX_WINDOW_S = 30.0


@dataclass(frozen=True)
class SpeechWindow:
    idx: int
    t_start: float
    t_end: float
    text: str


def chunk_segments(
    segments: Sequence[TranscriptSegment], max_window_s: float = MAX_WINDOW_S
) -> list[SpeechWindow]:
    """Agrupa segmentos consecutivos em janelas de duração ≤ ``max_window_s``.

    A janela seguinte recomeça no último segmento da anterior (sobreposição de 1 segmento),
    salvo quando isso não avançaria. Um segmento maior que o limite forma sua própria janela.
    """
    segs = sorted(segments, key=lambda s: (s.t_start, s.t_end))
    windows: list[SpeechWindow] = []
    i = 0
    while i < len(segs):
        j = i + 1
        while j < len(segs) and segs[j].t_end - segs[i].t_start <= max_window_s:
            j += 1
        group = segs[i:j]
        windows.append(
            SpeechWindow(
                idx=len(windows),
                t_start=group[0].t_start,
                t_end=group[-1].t_end,
                text=" ".join(s.text.strip() for s in group if s.text.strip()),
            )
        )
        if j >= len(segs):
            break
        i = j - 1 if j - 1 > i else j  # sobreposição de 1 segmento, sempre avançando
    return [w for w in windows if w.text]
