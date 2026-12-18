"""Tipos comuns (seção 5.6 do PRD)."""

from __future__ import annotations

import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class ErrorCode(StrEnum):
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    DURATION_EXCEEDED = "DURATION_EXCEEDED"
    YOUTUBE_DISABLED = "YOUTUBE_DISABLED"
    YOUTUBE_PLAYLIST_NOT_ALLOWED = "YOUTUBE_PLAYLIST_NOT_ALLOWED"
    YOUTUBE_BOT_CHECK = "YOUTUBE_BOT_CHECK"  # "Sign in to confirm..." / 403 / PO token
    YOUTUBE_UNAVAILABLE = "YOUTUBE_UNAVAILABLE"  # privado, removido, geo-block
    YOUTUBE_JS_RUNTIME_MISSING = "YOUTUBE_JS_RUNTIME_MISSING"
    VIDEO_NOT_FOUND = "VIDEO_NOT_FOUND"
    VIDEO_NOT_READY = "VIDEO_NOT_READY"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    STAGE_FAILED = "STAGE_FAILED"
    VLM_UNAVAILABLE = "VLM_UNAVAILABLE"
    VLM_RATE_LIMITED = "VLM_RATE_LIMITED"
    CLOUD_NOT_ALLOWED = "CLOUD_NOT_ALLOWED"


class ErrorBody(StrictModel):
    code: ErrorCode
    message: str
    hint: str | None = None  # ex.: "Envie o arquivo .mp4 via upload."


class ErrorResponse(StrictModel):
    error: ErrorBody


class Modality(StrEnum):
    VISUAL = "visual"
    SPEECH_SEM = "speech_sem"
    SPEECH_BM25 = "speech_bm25"


class HealthResponse(StrictModel):
    status: str  # "ok" | "degraded"
    version: str
    profile: str
    deps: dict[str, str]
    fake_models: bool


# ---- IDs determinísticos / únicos (PRD 5.6, "IDs") ----
def new_video_id() -> str:
    return f"vid_{uuid.uuid4().hex[:12]}"


def new_job_id() -> str:
    return f"job_{uuid.uuid4().hex[:12]}"


def frame_id(video_id: str, t_sec: float) -> str:
    """``{video_id}_f{t_ms:09d}``: determinístico, permite upsert idempotente."""
    return f"{video_id}_f{round(t_sec * 1000):09d}"


def scene_id(video_id: str, idx: int) -> str:
    return f"{video_id}_s{idx:04d}"


def seg_id(video_id: str, idx: int) -> str:
    return f"{video_id}_w{idx:05d}"
