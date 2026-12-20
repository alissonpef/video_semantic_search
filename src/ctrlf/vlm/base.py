"""VLM/LLM provider contract (PRD 5.14); caller validates the returned JSON."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class VLMError(Exception):
    """Provider failure; chain moves on to the next provider."""


class VLMUnavailable(VLMError):
    """Provider offline, missing model, timeout, or OOM."""


class VLMRateLimited(VLMError):
    """Local quota exhausted or HTTP 429 after retries."""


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
        """JSON response constrained to ``schema``; ``images`` are JPEG bytes."""
        ...
