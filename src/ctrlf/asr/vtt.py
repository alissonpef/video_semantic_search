"""Parser WebVTT (legendas do YouTube) e remoção das linhas repetidas do modo roll-up (RF-19).

As legendas automáticas do YouTube chegam em "roll-up": cada cue repete a linha anterior e
acrescenta a nova, com marcações por palavra (``<00:00:01.000><c> palavra</c>``) e cues de
transição de ~10 ms que só repetem o texto. ``dedup_rollup`` devolve só o texto novo de cada cue.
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
    lines: tuple[str, ...]  # texto limpo (sem tags/entidades), sem linhas vazias

    @property
    def text(self) -> str:
        return " ".join(self.lines)


def parse_timestamp(value: str) -> float:
    """``hh:mm:ss.mmm`` ou ``mm:ss.mmm`` (horas opcionais; aceita vírgula) → segundos."""
    match = _TIMESTAMP.match(value.strip())
    if match is None:
        raise ValueError(f"timestamp WebVTT inválido: {value!r}")
    hours, minutes, seconds, millis = match.groups()
    return (
        int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis.ljust(3, "0")) / 1000
    )


def clean_text(line: str) -> str:
    """Remove tags inline (``<c>``, ``<v Fulano>``, ``<i>``, timestamps) e decodifica entidades."""
    without_tags = _TAG.sub("", line)
    text = html.unescape(without_tags).replace("\u00a0", " ")
    return _SPACES.sub(" ", text).strip()


def has_inline_timing(raw: str) -> bool:
    """Marcações por palavra (``<00:00:01.000>``) só existem nas legendas automáticas."""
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
    """Um bloco pode ter mais de um cue se o separador for uma linha só com espaços."""
    arrows = [i for i, line in enumerate(lines) if "-->" in line]
    cues = []
    for n, i in enumerate(arrows):
        stop = arrows[n + 1] if n + 1 < len(arrows) else len(lines)
        cue = _parse_cue(lines[i], lines[i + 1 : stop])
        if cue is not None:
            cues.append(cue)
    return cues


def parse_vtt(raw: str) -> list[VttCue]:
    """Cues em ordem de início. Ignora cabeçalho, ``NOTE``, ``STYLE``, ``REGION`` e cues vazios."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    # Só linhas vazias de verdade separam blocos: o YouTube põe linhas com " " dentro dos cues.
    blocks = re.split(r"\n{2,}", text)
    cues: list[VttCue] = []
    for i, block in enumerate(blocks):
        lines = block.split("\n")
        first = lines[0].strip() if lines else ""
        if i == 0 and first.startswith("WEBVTT"):
            lines = lines[1:]  # cabeçalho; metadados (Kind:, Language:) não têm "-->"
            if not any("-->" in line for line in lines):
                continue
        if first.startswith(_SKIP_BLOCKS):
            continue
        cues.extend(_parse_block(lines))
    return sorted(cues, key=lambda c: (c.start, c.end))


def _overlap(previous: Sequence[str], current: Sequence[str]) -> int:
    """Maior ``k`` tal que as ``k`` primeiras linhas de ``current`` repetem o fim de
    ``previous``."""
    for k in range(min(len(previous), len(current)), 0, -1):
        if tuple(previous[-k:]) == tuple(current[:k]):
            return k
    return 0


def dedup_rollup(cues: Sequence[VttCue]) -> list[VttCue]:
    """Mantém só as linhas novas de cada cue; cues que só repetem texto estendem o anterior."""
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
    """Fração de cues cujo início repete o fim do cue anterior (padrão das legendas automáticas)."""
    if len(cues) < _MIN_CUES:
        return 0.0
    repeated = sum(_overlap(a.lines, b.lines) > 0 for a, b in itertools.pairwise(cues))
    return repeated / (len(cues) - 1)
