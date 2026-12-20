"""Schemas da busca (PRD 5.6)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from ctrlf.schemas.primitives import Modality, StrictModel


class SearchMode(StrEnum):
    VISUAL = "visual"
    SPEECH = "speech"
    HYBRID = "hybrid"


class FusionWeights(StrictModel):
    visual: float = Field(default=1.0, ge=0.0, le=5.0)
    speech_sem: float = Field(default=1.0, ge=0.0, le=5.0)
    speech_bm25: float = Field(default=0.7, ge=0.0, le=5.0)


class SearchRequest(StrictModel):
    query: str = Field(min_length=1, max_length=300)
    mode: SearchMode = SearchMode.HYBRID
    top_k: int = Field(default=10, ge=1, le=50)
    video_ids: list[str] | None = None
    object_classes: list[str] | None = None  # v1: filtra hits cuja janela contém track da classe
    weights: FusionWeights | None = None  # None => valores do Settings
    debug: bool = False


class SearchHit(StrictModel):
    rank: int = Field(ge=1)
    video_id: str
    video_title: str | None
    t_start: float = Field(ge=0)
    t_end: float = Field(ge=0)
    t_best: float = Field(ge=0)  # timestamp para seek
    score: float  # score RRF fundido
    modalities: list[Modality]
    thumbnail_url: str | None  # "/frames/{frame_id}.jpg"
    transcript_snippet: str | None = Field(default=None, max_length=300)
    debug: dict[str, float | int] | None = None  # ranks/scores por modalidade


class SearchResponse(StrictModel):
    query: str
    mode: SearchMode
    hits: list[SearchHit]
    latency_ms: float
    degraded: list[str] = Field(
        default_factory=list, json_schema_extra={"default": []}
    )  # ex.: ["speech_sem: chroma timeout"]
