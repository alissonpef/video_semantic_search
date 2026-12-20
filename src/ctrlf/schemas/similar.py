"""Cenas semelhantes (PRD 5.6, RF-22)."""

from __future__ import annotations

from pydantic import Field

from ctrlf.schemas.primitives import StrictModel


class SimilarRequest(StrictModel):
    video_id: str
    t: float = Field(ge=0)
    top_k: int = Field(default=10, ge=1, le=50)
    exclude_same_video: bool = False


class SimilarHit(StrictModel):
    video_id: str
    scene_idx: int
    t_start: float
    t_end: float
    t_best: float
    similarity: float = Field(ge=-1.0, le=1.0)
    thumbnail_url: str


class SimilarResponse(StrictModel):
    query_scene: SimilarHit
    hits: list[SimilarHit]
