"""Capítulos (PRD 5.6 / 5.12)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctrlf.schemas.primitives import StrictModel

ProviderName = Literal["ollama", "gemini", "none"]
ChapterSource = Literal["llm:ollama", "llm:gemini", "heuristic"]


class Chapter(StrictModel):
    idx: int = Field(ge=0)
    t_start: float
    t_end: float
    title: str = Field(max_length=60)
    summary: str = Field(max_length=300)
    keywords: list[str] = Field(default_factory=list, max_length=8)
    source: ChapterSource


class ChaptersResponse(StrictModel):
    video_id: str
    chapters: list[Chapter]


class RegenerateChaptersRequest(StrictModel):
    """Corpo opcional de ``POST /videos/{id}/chapters:regenerate`` (PRD 5.7)."""

    provider_chain: list[ProviderName] | None = Field(default=None, min_length=1)


class RegenerateChaptersResponse(StrictModel):
    job_id: str
