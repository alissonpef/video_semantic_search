"""VLM/LLM: provedores (Ollama local, Gemini opt-in), rate limiting e a cadeia com fallback."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ctrlf.config import Settings
from ctrlf.vlm.base import VLMError, VLMProvider, VLMRateLimited, VLMUnavailable
from ctrlf.vlm.chain import ChainResult, ChainUnavailable, VLMChain
from ctrlf.vlm.fake import FakeVLM
from ctrlf.vlm.ratelimit import MemoryStore, RateLimiter, RedisStore

__all__ = [
    "ChainResult",
    "ChainUnavailable",
    "VLMChain",
    "VLMError",
    "VLMProvider",
    "VLMRateLimited",
    "VLMUnavailable",
    "default_limiter",
    "get_vlm_chain",
]


def default_limiter(settings: Settings) -> RateLimiter:
    """Redis compartilhado (API + worker) e contadores em ``vlm_usage``; em memória no modo fake."""
    from ctrlf.db.repo_identify import VlmUsageRepo  # noqa: PLC0415

    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    store = MemoryStore() if settings.fake_models else RedisStore.from_url(settings.redis_url)
    return RateLimiter(
        store,
        rpm=settings.gemini_rpm,
        rpd=settings.gemini_rpd,
        usage=VlmUsageRepo(settings.sqlite_path),
    )


def _real_providers(settings: Settings, limiter: RateLimiter) -> dict[str, Any]:
    """Fábricas preguiçosas: o Gemini só é instanciado se a cadeia chegar nele."""
    from ctrlf.vlm.gemini import GeminiVLM  # noqa: PLC0415
    from ctrlf.vlm.ollama import OllamaVLM  # noqa: PLC0415

    if not (settings.ollama_vlm_model is not None):
        raise ValueError("Ollama model must be configured")
    return {
        "ollama": lambda: OllamaVLM(settings.ollama_base_url, settings.ollama_vlm_model or ""),
        "gemini": lambda: GeminiVLM(
            settings.gemini_api_key,
            settings.gemini_model,
            fallback_model=settings.gemini_fallback_model,
            limiter=limiter,
        ),
    }


def get_vlm_chain(
    settings: Settings,
    *,
    providers: Mapping[str, Any] | None = None,
    limiter: RateLimiter | None = None,
    on_outcome: Callable[[str, str], None] | None = None,
) -> VLMChain:
    """Cadeia conforme ``VLM_PROVIDER_CHAIN``. Com ``CTRLF_FAKE_MODELS=1`` usa ``FakeVLM``
    (resposta ``{}``; o chamador valida e cai no fallback). ``providers`` injeta provedores
    (ou fábricas sem argumentos) por nome."""
    limiter = limiter or default_limiter(settings)
    if providers is None:
        if settings.fake_models:
            providers = {
                "ollama": FakeVLM(name="ollama"),
                "gemini": FakeVLM(name="gemini", is_cloud=True),
            }
        else:
            providers = _real_providers(settings, limiter)
    return VLMChain(settings, providers, limiter=limiter, on_outcome=on_outcome)
