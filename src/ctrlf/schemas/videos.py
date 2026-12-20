"""Schemas de vídeos e ingestão (PRD 5.6)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import Field, HttpUrl

from ctrlf.schemas.primitives import StrictModel


class VideoSource(StrEnum):
    UPLOAD = "upload"
    YOUTUBE = "youtube"
    PEXELS = "pexels"
    DATASET = "dataset"


class VideoStatus(StrEnum):
    PENDING = "pending"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class YouTubeIngestRequest(StrictModel):
    url: HttpUrl
    use_youtube_captions: bool = True
    cloud_vlm_allowed: bool = False
    title: str | None = Field(default=None, max_length=200)


class UploadOptions(StrictModel):  # enviado como campo form "options" (JSON)
    cloud_vlm_allowed: bool = False
    license: Literal["own", "pexels", "cc-by", "cc-by-sa", "unknown"] = "unknown"
    title: str | None = Field(default=None, max_length=200)


class IngestResponse(StrictModel):
    video_id: str
    job_id: str | None  # None quando deduplicated=True e já indexado
    deduplicated: bool = False
    status_url: str  # "/jobs/{job_id}"
    events_url: str  # "/jobs/{job_id}/events"


class VideoOut(StrictModel):
    id: str
    source: VideoSource
    source_ref: str | None
    title: str | None
    license: str
    duration_s: float | None
    fps: float | None
    width: int | None
    height: int | None
    has_audio: bool | None
    status: VideoStatus
    cloud_vlm_allowed: bool
    n_scenes: int = 0
    n_frames: int = 0
    n_segments: int = 0
    created_at: datetime
    stream_url: str  # "/videos/{id}/stream"
