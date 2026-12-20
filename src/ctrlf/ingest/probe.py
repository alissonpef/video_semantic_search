"""Media validation with ``ffprobe`` (RF-04)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

PROBE_TIMEOUT_S = 60
VFR_TOLERANCE = 0.02  # relative difference between r_frame_rate and avg_frame_rate


@dataclass(frozen=True)
class ProbeResult:
    duration_s: float
    fps: float | None
    width: int
    height: int
    has_audio: bool
    is_vfr: bool
    codec: str | None


def _rate(value: str | None) -> float | None:
    """Convert ``"30000/1001"`` to float; ``0/0`` and empty values become ``None``."""
    if not value or "/" not in value:
        try:
            return float(value) if value else None
        except ValueError:
            return None
    num, den = value.split("/", 1)
    try:
        n, d = float(num), float(den)
    except ValueError:
        return None
    return n / d if d else None


def parse_probe(data: dict[str, Any]) -> ProbeResult:
    """Parse ffprobe JSON output; raise ``UNSUPPORTED_MEDIA`` if there is no video stream."""
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1
        ),
        None,
    )
    if video is None:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA,
            "The file does not contain a video stream.",
            hint="Upload an .mp4, .mov, or .mkv file with video.",
        )
    duration = None
    for raw in (data.get("format", {}).get("duration"), video.get("duration")):
        try:
            duration = float(raw)
            break
        except (TypeError, ValueError):
            continue
    if not duration or duration <= 0:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA,
            "Could not determine video duration.",
            hint="The file may be corrupted; try re-exporting it.",
        )
    avg, real = _rate(video.get("avg_frame_rate")), _rate(video.get("r_frame_rate"))
    fps = avg or real
    is_vfr = bool(avg and real and abs(avg - real) / real > VFR_TOLERANCE)
    return ProbeResult(
        duration_s=duration,
        fps=fps,
        width=int(video.get("width") or 0),
        height=int(video.get("height") or 0),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        is_vfr=is_vfr,
        codec=video.get("codec_name"),
    )


def probe(path: Path | str) -> ProbeResult:
    """Run ffprobe and return video metadata."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise AppError(
            ErrorCode.STAGE_FAILED,
            "ffprobe not found on PATH.",
            hint="Install ffmpeg (the Docker image already includes it).",
        )
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA, "ffprobe timed out while reading the file."
        ) from exc
    if proc.returncode != 0:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA,
            "The file is not valid video media.",
            hint="Upload an .mp4, .mov, or .mkv file.",
        )
    try:
        return parse_probe(json.loads(proc.stdout or "{}"))
    except json.JSONDecodeError as exc:
        raise AppError(ErrorCode.UNSUPPORTED_MEDIA, "Invalid ffprobe output.") from exc
