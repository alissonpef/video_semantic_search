"""~30 s windows built from ASR segments, with a 1-segment overlap (RF-11)."""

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
    """Group consecutive segments into windows of duration ≤ ``max_window_s``.

    The next window starts at the last segment of the previous one (1-segment overlap),
    unless doing so would not advance. A segment longer than the limit forms its own window.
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
        i = j - 1 if j - 1 > i else j  # 1-segment overlap, always advancing
    return [w for w in windows if w.text]
