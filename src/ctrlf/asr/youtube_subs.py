"""YouTube captions downloaded by yt-dlp → transcript segments (RF-19).

yt-dlp writes manual and automatic captions with the same naming scheme (``{video_id}.{lang}.vtt``)
and, when both exist for a language, downloads only the manual track. The source is therefore
inferred from content: automatic captions carry per-word timing tags (``<00:00:01.000>``) and
repeat the previous line (roll-up); manual captions do not. Priority: manual > auto; within each
type, pt > en.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ctrlf.asr.base import TranscriptSegment
from ctrlf.asr.vtt import dedup_rollup, has_inline_timing, parse_vtt, rollup_ratio

log = logging.getLogger(__name__)

CaptionSource = Literal["yt_manual", "yt_auto"]
LANG_PRIORITY = ("pt", "en")
ROLLUP_MIN_RATIO = 0.5  # ≥ 50% of cues repeating the previous one ⇒ roll-up (auto)


@dataclass(frozen=True)
class SubtitleTrack:
    path: Path
    lang: str  # filename language code (e.g., "pt-BR", "en-orig")
    source: CaptionSource
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def base_lang(self) -> str:
        return base_lang(self.lang)


@dataclass(frozen=True)
class Captions:
    manual: SubtitleTrack | None = None
    auto: SubtitleTrack | None = None


def base_lang(code: str) -> str:
    return code.split("-", maxsplit=1)[0].split("_", maxsplit=1)[0].lower()


def lang_of(path: Path, video_id: str) -> str:
    """``{video_id}.{lang}.vtt`` → ``lang`` (empty if filename does not match yt-dlp pattern)."""
    name = path.name
    prefix, suffix = f"{video_id}.", ".vtt"
    if not (name.startswith(prefix) and name.lower().endswith(suffix)):
        return ""
    return name[len(prefix) : -len(suffix)]


def subtitle_files(directory: Path, video_id: str) -> list[Path]:
    return sorted(directory.glob(f"{video_id}.*.vtt"))


def classify(raw: str) -> CaptionSource:
    if has_inline_timing(raw) or rollup_ratio(parse_vtt(raw)) >= ROLLUP_MIN_RATIO:
        return "yt_auto"
    return "yt_manual"


def to_segments(raw: str, lang: str) -> list[TranscriptSegment]:
    cues = dedup_rollup(parse_vtt(raw))
    return [TranscriptSegment(c.start, c.end, c.text, lang or None) for c in cues]


def load_track(path: Path, video_id: str) -> SubtitleTrack | None:
    """Read and classify a ``.vtt`` file; ``None`` if lang is not pt/en or there is no text."""
    lang = lang_of(path, video_id)
    if base_lang(lang) not in LANG_PRIORITY:
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        log.warning("unreadable subtitle %s: %s", path.name, exc)
        return None
    segments = to_segments(raw, base_lang(lang))
    if not segments:
        return None
    return SubtitleTrack(path, lang, classify(raw), segments)


def _rank(track: SubtitleTrack) -> tuple[int, int, str]:
    # pt before en; "pt" before "pt-BR"/"en-orig"; stable tie-break by code
    return LANG_PRIORITY.index(track.base_lang), len(track.lang), track.lang


def pick_best(tracks: Iterable[SubtitleTrack]) -> Captions:
    """Best manual caption track and best automatic one (either may be missing)."""
    by_source: dict[str, list[SubtitleTrack]] = {"yt_manual": [], "yt_auto": []}
    for track in tracks:
        by_source[track.source].append(track)
    manual = min(by_source["yt_manual"], key=_rank, default=None)
    auto = min(by_source["yt_auto"], key=_rank, default=None)
    return Captions(manual, auto)


def load_captions(paths: Sequence[Path], video_id: str) -> Captions:
    tracks = [t for t in (load_track(p, video_id) for p in paths) if t is not None]
    captions = pick_best(tracks)
    log.info(
        "YouTube captions: manual=%s auto=%s",
        captions.manual.lang if captions.manual else None,
        captions.auto.lang if captions.auto else None,
        extra={"video_id": video_id},
    )
    return captions
