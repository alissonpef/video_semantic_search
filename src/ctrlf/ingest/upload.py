"""Upload handling: stream to ``data/incoming/``, SHA-256, limits, and validation."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ctrlf.errors import AppError
from ctrlf.ingest.probe import ProbeResult, probe
from ctrlf.schemas.primitives import ErrorCode

ALLOWED_SUFFIXES = (".mp4", ".mov", ".mkv")
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    sha256: str
    size_bytes: int


def suffix_of(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AppError(
            ErrorCode.UNSUPPORTED_MEDIA,
            f"Unsupported extension: {suffix or '(none)'}.",
            hint="Upload an .mp4, .mov, or .mkv file.",
        )
    return suffix


def _chunks(source: BinaryIO) -> Iterator[bytes]:
    while block := source.read(CHUNK_BYTES):
        yield block


def _copy_limited(source: BinaryIO, dest: Path, max_bytes: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with dest.open("wb") as out:
        for block in _chunks(source):
            size += len(block)
            if size > max_bytes:
                raise AppError(
                    ErrorCode.FILE_TOO_LARGE,
                    f"The file exceeds the limit of {max_bytes // (1024 * 1024)} MB.",
                    hint="Reduce the file size or increase MAX_UPLOAD_MB.",
                )
            digest.update(block)
            out.write(block)
    return digest.hexdigest(), size


def store_stream(source: BinaryIO, dest_dir: Path, suffix: str, max_bytes: int) -> StoredUpload:
    """Write stream to ``dest_dir`` while computing SHA-256; abort if it exceeds ``max_bytes``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / f"upload_{os.urandom(6).hex()}{suffix}.part"
    try:
        sha256, size = _copy_limited(source, tmp, max_bytes)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return StoredUpload(path=tmp, sha256=sha256, size_bytes=size)


def validate_media(path: Path, max_minutes: float) -> ProbeResult:
    """ffprobe + duration limit (RNF-13)."""
    result = probe(path)
    if result.duration_s > max_minutes * 60:
        raise AppError(
            ErrorCode.DURATION_EXCEEDED,
            f"Video is {result.duration_s / 60:.1f} min; the limit is {max_minutes} min.",
            hint="Trim the video or increase MAX_VIDEO_MINUTES.",
        )
    return result
