"""YouTube URL ingestion via yt-dlp (RF-03): best-effort, disabled by default."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

from ctrlf.config import Settings
from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

log = logging.getLogger(__name__)

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
_VIDEO_ID = re.compile(r"^[\w-]{11}$")
FORMAT = (
    "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]"  # RNF-13: ≤ 720p
)
SUBTITLE_LANGS = ["pt.*", "en.*"]
RETRY_DELAYS_S = (30, 120)  # network errors only (PRD 5.10)
UPLOAD_HINT = "Download the video file and upload it directly."

_BOT = ("sign in to confirm", "http error 403", "po token", "not a bot")
_UNAVAILABLE = (
    "video unavailable",
    "private video",
    "this video is private",
    "has been removed",
    "not available in your country",
    "members-only",
    "copyright",
    "age-restricted",
    "age restricted",
)
_JS_RUNTIME = ("javascript runtime", "js runtime", "no supported javascript", "deno")
_NETWORK = ("timed out", "connection", "temporary failure", "unable to download", "network")


@dataclass(frozen=True)
class YoutubeResult:
    path: Path
    title: str | None
    youtube_id: str
    subtitle_paths: list[Path] = field(default_factory=list)


def parse_youtube_url(url: str) -> str:
    """Validate that ``url`` is a **single** video and return its ID. Playlists/channels → 422."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA,
            "The URL is not a YouTube video.",
            hint="Paste the link to a single video (youtube.com/watch?v=... or youtu.be/...).",
            status_code=422,
        )
    query = parse_qs(parsed.query)
    path = parsed.path.rstrip("/")
    video_id: str | None = None
    if host == "youtu.be":
        video_id = path.lstrip("/").split("/")[0]
    elif path == "/watch":
        if values := query.get("v"):
            video_id = values[0]
    elif path.startswith(("/shorts/", "/embed/", "/live/")):
        parts = path.split("/")
        min_parts = 2
        video_id = parts[2] if len(parts) > min_parts else None
    if not video_id or not _VIDEO_ID.match(video_id):
        raise AppError(
            ErrorCode.YOUTUBE_PLAYLIST_NOT_ALLOWED,
            "Playlists, channels, and links without a specific video are not accepted.",
            hint="Submit a single video URL (one at a time).",
        )
    return video_id


def classify_error(message: str) -> tuple[ErrorCode, bool]:
    """Map a yt-dlp error message to ``(ErrorCode, retryable)``."""
    low = message.lower()
    if any(s in low for s in _JS_RUNTIME):
        return ErrorCode.YOUTUBE_JS_RUNTIME_MISSING, False
    if any(s in low for s in _BOT):
        return ErrorCode.YOUTUBE_BOT_CHECK, False
    if any(s in low for s in _UNAVAILABLE):
        return ErrorCode.YOUTUBE_UNAVAILABLE, False
    return ErrorCode.YOUTUBE_UNAVAILABLE, any(s in low for s in _NETWORK)


def _hint(code: ErrorCode) -> str:
    if code is ErrorCode.YOUTUBE_JS_RUNTIME_MISSING:
        return f"The worker requires Deno (≥ 2.3.0) to resolve YouTube. {UPLOAD_HINT}"
    return UPLOAD_HINT


def _find_file(dest_dir: Path, video_id: str, info: dict[str, Any]) -> Path:
    for item in info.get("requested_downloads") or []:
        path = item.get("filepath")
        if path and Path(path).exists():
            return Path(path)
    candidates = sorted(dest_dir.glob(f"{video_id}.mp4"))
    if candidates:
        return candidates[0]
    raise AppError(
        ErrorCode.YOUTUBE_UNAVAILABLE, "Download finished without producing a file.", UPLOAD_HINT
    )


def _validate_probe(probe: dict[str, Any] | None, settings: Settings, max_seconds: int) -> None:
    if probe is None:
        raise AppError(ErrorCode.YOUTUBE_UNAVAILABLE, "Video unavailable.", UPLOAD_HINT)
    if probe.get("_type") == "playlist" or probe.get("entries"):
        raise AppError(
            ErrorCode.YOUTUBE_PLAYLIST_NOT_ALLOWED,
            "The URL points to a playlist.",
            "Submit a single video URL.",
        )
    duration = probe.get("duration")
    if probe.get("is_live") or (duration and duration > max_seconds):
        raise AppError(
            ErrorCode.DURATION_EXCEEDED,
            f"Video exceeds {settings.max_video_minutes} min (or is a livestream).",
            "Use a shorter video or increase MAX_VIDEO_MINUTES.",
        )


def _extract_once(
    factory: Callable[[dict[str, Any]], Any],
    opts: dict[str, Any],
    url: str,
    settings: Settings,
    max_seconds: int,
) -> dict[str, Any]:
    with factory(opts) as ydl:
        _validate_probe(ydl.extract_info(url, download=False), settings, max_seconds)
        info: dict[str, Any] | None = ydl.extract_info(url, download=True)
    if info is None:
        raise AppError(
            ErrorCode.DURATION_EXCEEDED,
            f"Video rejected by duration filter ({settings.max_video_minutes} min).",
            "Use a shorter video or increase MAX_VIDEO_MINUTES.",
        )
    return info


def _ydl_opts(
    dest_dir: Path,
    video_id: str,
    settings: Settings,
    max_seconds: int,
    on_progress: Callable[[float, str | None], None] | None,
) -> dict[str, Any]:
    import yt_dlp  # noqa: PLC0415

    def hook(data: dict[str, Any]) -> None:
        if on_progress and data.get("status") == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            if total:
                done = float(data.get("downloaded_bytes") or 0)
                on_progress(min(done / total, 1.0), f"downloading {done / total:.0%}")

    opts: dict[str, Any] = {
        "outtmpl": str(dest_dir / f"{video_id}.%(ext)s"),
        "noplaylist": True,
        "format": FORMAT,
        "merge_output_format": "mp4",
        "match_filter": yt_dlp.utils.match_filter_func(f"duration <= {max_seconds} & !is_live"),
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": SUBTITLE_LANGS,
        "subtitlesformat": "vtt",
        "progress_hooks": [hook],
        "quiet": True,
        "no_warnings": True,
    }
    if settings.ytdlp_cookies_file:  # discouraged (R-03); never log the path
        opts["cookiefile"] = settings.ytdlp_cookies_file
    return opts


def download_youtube(  # noqa: PLR0913
    url: str,
    dest_dir: Path,
    video_id: str,
    settings: Settings,
    *,
    on_progress: Callable[[float, str | None], None] | None = None,
    sleep: Callable[[float], None] = lambda _seconds: None,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> YoutubeResult:
    """Download a single video (≤ 720p, ≤ ``max_video_minutes``), retrying network errors only."""
    import yt_dlp  # noqa: PLC0415

    factory = ydl_factory or cast("Callable[[dict[str, Any]], Any]", yt_dlp.YoutubeDL)
    youtube_id = parse_youtube_url(url)
    max_seconds = settings.max_video_minutes * 60
    opts = _ydl_opts(dest_dir, video_id, settings, max_seconds, on_progress)

    attempts = len(RETRY_DELAYS_S) + 1
    for attempt in range(attempts):
        try:
            info = _extract_once(factory, opts, url, settings, max_seconds)
            path = _find_file(dest_dir, video_id, info)
            subs = sorted(dest_dir.glob(f"{video_id}*.vtt"))
            return YoutubeResult(path, info.get("title"), info.get("id") or youtube_id, subs)
        except AppError:
            raise
        except Exception as exc:
            code, retryable = classify_error(str(exc))
            if retryable and attempt < attempts - 1:
                delay = RETRY_DELAYS_S[attempt]
                log.warning("download failed (network); retrying in %ss", delay)
                sleep(delay)
                continue
            raise AppError(
                code,
                f"Failed to download from YouTube: {str(exc).splitlines()[0][:200]}",
                _hint(code),
            ) from exc
    raise AssertionError("unreachable")  # pragma: no cover
