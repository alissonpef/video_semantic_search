"""WebVTT parser (YouTube captions) and roll-up line deduplication (RF-19).

Automatic YouTube captions arrive in "roll-up" mode: each cue repeats the previous line and
appends the new one, with per-word timing tags (``<00:00:01.000><c> word</c>``) and ~10 ms
transition cues that only repeat existing text. ``dedup_rollup`` returns only the new text
from each cue.
"""

from __future__ import annotations

import html
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass

_TIMESTAMP = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})$")
_INLINE_TIMING = re.compile(r"<\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}>")
_TAG = re.compile(r"<[^>]*>")
_SPACES = re.compile(r"\s+")
_SKIP_BLOCKS = ("NOTE", "STYLE", "REGION")


@dataclass(frozen=True)
class VttCue:
    start: float
    end: float
    lines: tuple[str, ...]  # clean text (no tags/entities), no empty lines

    @property
    def text(self) -> str:
        return " ".join(self.lines)


def parse_timestamp(value: str) -> float:
    """``hh:mm:ss.mmm`` or ``mm:ss.mmm`` (optional hours; comma accepted) → seconds."""
    match = _TIMESTAMP.match(value.strip())
    if match is None:
        raise ValueError(f"invalid WebVTT timestamp: {value!r}")
    hours, minutes, seconds, millis = match.groups()
    return (
        int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis.ljust(3, "0")) / 1000
    )


def clean_text(line: str) -> str:
    """Strip inline tags (``<c>``, ``<v Speaker>``, ``<i>``, timestamps) and unescape entities."""
    without_tags = _TAG.sub("", line)
    text = html.unescape(without_tags).replace("\u00a0", " ")
    return _SPACES.sub(" ", text).strip()


def has_inline_timing(raw: str) -> bool:
    """Per-word timing tags (``<00:00:01.000>``) appear only in automatic captions."""
    return bool(_INLINE_TIMING.search(raw))


def _parse_cue(timing: str, body: list[str]) -> VttCue | None:
    left, right = timing.split("-->", 1)
    right_parts = right.split()
    if not right_parts:
        return None
    try:
        start, end = parse_timestamp(left), parse_timestamp(right_parts[0])
    except ValueError:
        return None
    text = tuple(t for t in (clean_text(line) for line in body) if t)
    if not text or end < start:
        return None
    return VttCue(start, end, text)


def _parse_block(lines: list[str]) -> list[VttCue]:
    """A block may contain multiple cues if separated by a whitespace-only line."""
    arrows = [i for i, line in enumerate(lines) if "-->" in line]
    cues = []
    for n, i in enumerate(arrows):
        stop = arrows[n + 1] if n + 1 < len(arrows) else len(lines)
        cue = _parse_cue(lines[i], lines[i + 1 : stop])
        if cue is not None:
            cues.append(cue)
    return cues


def parse_vtt(raw: str) -> list[VttCue]:
    """Cues ordered by start time. Ignores header, ``NOTE``, ``STYLE``, ``REGION``, and blanks."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    # Only truly empty lines separate blocks: YouTube inserts lines with " " inside cues.
    blocks = re.split(r"\n{2,}", text)
    cues: list[VttCue] = []
    for i, block in enumerate(blocks):
        lines = block.split("\n")
        first = lines[0].strip() if lines else ""
        if i == 0 and first.startswith("WEBVTT"):
            lines = lines[1:]  # header; metadata (Kind:, Language:) contains no "-->"
            if not any("-->" in line for line in lines):
                continue
        if first.startswith(_SKIP_BLOCKS):
            continue
        cues.extend(_parse_block(lines))
    return sorted(cues, key=lambda c: (c.start, c.end))


def _overlap(previous: Sequence[str], current: Sequence[str]) -> int:
    """Largest ``k`` such that the first ``k`` lines of ``current`` repeat the end of
    ``previous``."""
    for k in range(min(len(previous), len(current)), 0, -1):
        if tuple(previous[-k:]) == tuple(current[:k]):
            return k
    return 0


def dedup_rollup(cues: Sequence[VttCue]) -> list[VttCue]:
    """Keep only new lines from each cue; duplicate-only cues extend the previous one."""
    out: list[VttCue] = []
    previous: tuple[str, ...] = ()
    for cue in cues:
        new = cue.lines[_overlap(previous, cue.lines) :]
        previous = cue.lines
        if new:
            out.append(VttCue(cue.start, cue.end, new))
        elif out:
            last = out[-1]
            out[-1] = VttCue(last.start, max(last.end, cue.end), last.lines)
    return out


_MIN_CUES = 2


def rollup_ratio(cues: Sequence[VttCue]) -> float:
    """Fraction of cues whose start repeats the end of the previous cue (auto-caption pattern)."""
    if len(cues) < _MIN_CUES:
        return 0.0
    repeated = sum(_overlap(a.lines, b.lines) > 0 for a, b in itertools.pairwise(cues))
    return repeated / (len(cues) - 1)
