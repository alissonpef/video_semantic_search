"""Contrato dos provedores de VLM/LLM (PRD 5.14); o chamador valida o JSON devolvido."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class VLMError(Exception):
    """Falha do provedor; a cadeia passa para o próximo."""


class VLMUnavailable(VLMError):
    """Provedor fora do ar, sem modelo, timeout ou OOM."""


class VLMRateLimited(VLMError):
    """Cota local esgotada ou HTTP 429 depois dos retries."""


class VLMProvider(Protocol):
    name: str  # "ollama" | "gemini" | "fake"
    is_cloud: bool

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        timeout_s: float = 60,
    ) -> dict[str, Any]:
        """Resposta JSON restrita a ``schema``; ``images`` são JPEG em bytes."""
        ...
