"""Job and progress schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import Field

from ctrlf.schemas.primitives import ErrorCode, StrictModel


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Stage(StrEnum):
    DOWNLOAD = "download"
    PROBE = "probe"
    SCENES = "scenes"
    FRAMES = "frames"
    VISUAL_EMBED = "visual_embed"
    TRANSCRIBE = "transcribe"
    SPEECH_INDEX = "speech_index"
    DETECT_TRACK = "detect_track"
    CHAPTERS = "chapters"
    FINALIZE = "finalize"


# Weights for global progress (sum to 1.0). Disabled stages are redistributed
# proportionally among the active ones.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.DOWNLOAD: 0.10,
    Stage.PROBE: 0.02,
    Stage.SCENES: 0.10,
    Stage.FRAMES: 0.08,
    Stage.VISUAL_EMBED: 0.25,
    Stage.TRANSCRIBE: 0.25,
    Stage.SPEECH_INDEX: 0.05,
    Stage.DETECT_TRACK: 0.10,
    Stage.CHAPTERS: 0.04,
    Stage.FINALIZE: 0.01,
}

TERMINAL_STATUSES = frozenset({JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED})


class JobError(StrictModel):
    code: ErrorCode
    message: str
    stage: Stage | None = None


class JobProgress(StrictModel):
    job_id: str
    video_id: str
    kind: Literal["index_video", "chapters", "reindex"]
    status: JobStatus
    stage: Stage | None
    progress: float = Field(ge=0.0, le=1.0)  # global
    stage_progress: float = Field(ge=0.0, le=1.0)
    message: str | None = None  # e.g., "frames 120/256"
    stages_done: list[Stage] = Field(default_factory=list, json_schema_extra={"default": []})
    eta_seconds: float | None = None
    error: JobError | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
