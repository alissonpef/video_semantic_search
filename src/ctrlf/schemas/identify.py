"""Schemas da identificação de objeto (PRD 5.6/5.13)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ctrlf.schemas.primitives import StrictModel


class BBox(StrictModel):  # coordenadas normalizadas [0,1]
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)


class IdentifyRequest(StrictModel):
    video_id: str
    t: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    provider: Literal["auto", "ollama", "gemini", "none"] = "auto"
    top_k: int = Field(default=5, ge=1, le=10)


class Candidate(StrictModel):
    label_pt: str
    label_en: str
    prob: float = Field(ge=0, le=1)  # softmax dos logits SigLIP no vocabulário


class VLMVerdict(StrictModel):
    provider: Literal["ollama", "gemini"]
    model: str
    label_pt: str
    picked_from_candidates: bool
    self_confidence: float = Field(ge=0, le=1)  # autodeclarada => NÃO calibrada
    rationale: str = Field(max_length=200)


class SearchLink(StrictModel):
    engine: Literal["google", "bing", "duckduckgo"]
    url: str


class IdentifyResponse(StrictModel):
    id: str
    box: BBox
    box_source: Literal["detector", "fallback_window"]  # sem caixa: janela 25% centrada no clique
    detector_class: str | None
    detector_conf: float | None
    candidates: list[Candidate]
    vlm: VLMVerdict | None
    final_label_pt: str
    confidence: float = Field(ge=0, le=1)
    confidence_level: Literal["alta", "media", "baixa"]
    calibrated: bool  # True só após calibração no eval (seção 6.5)
    search_links: list[SearchLink]
    crop_url: str
    warnings: list[str] = Field(default_factory=list, json_schema_extra={"default": []})
    latency_ms: float


class IdentifyFeedback(StrictModel):
    """Corpo de ``POST /identify/{id}/feedback`` (rota aditiva; 👍 = correct, 👎 = wrong)."""

    feedback: Literal["correct", "wrong"]


class IdentifyFeedbackResponse(StrictModel):
    id: str
    user_feedback: Literal["correct", "wrong"]
