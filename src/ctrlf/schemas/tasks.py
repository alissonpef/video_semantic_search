"""Payload das tasks RQ, serializado como JSON (PRD 5.6)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctrlf.schemas.primitives import StrictModel
from ctrlf.schemas.videos import VideoSource


class IndexOptions(StrictModel):
    profile: Literal["cpu", "gpu", "gpu-small"]
    visual_fps: float = Field(gt=0, le=5)
    asr_engine: Literal["faster_whisper", "none"]
    use_youtube_captions: bool
    detect_track: bool  # P1
    chapters: bool  # P1


class IndexVideoTask(StrictModel):
    task: Literal["index_video"] = "index_video"
    schema_version: Literal[1] = 1
    job_id: str
    video_id: str
    source: VideoSource
    source_ref: str  # caminho local ou URL
    options: IndexOptions
    resume: bool = False  # True em retry: pula stages_done


class ChaptersTask(StrictModel):
    task: Literal["chapters"] = "chapters"
    schema_version: Literal[1] = 1
    job_id: str
    video_id: str
    provider_chain: list[Literal["ollama", "gemini", "none"]]
