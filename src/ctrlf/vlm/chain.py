"""VLM provider chain (PRD 5.14): ``VLM_PROVIDER_CHAIN``, e.g. ``ollama,gemini,none``.

Rules:
- ``none`` ends the chain (no VLM);
- cloud providers (``is_cloud``) are eligible only with ``GEMINI_API_KEY`` **and**
  ``cloud_allowed=True`` (per-video opt-in); otherwise skipped with no call;
- when the local daily limit is exhausted, the provider is skipped with no call
  (warning ``"gemini: local daily quota exhausted"``);
- ``VLMError`` -> warning and next provider; none succeeded -> ``VLMUnavailable``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ctrlf.config import Settings
from ctrlf.vlm.base import VLMError, VLMProvider, VLMRateLimited, VLMUnavailable
from ctrlf.vlm.ratelimit import RateLimiter, daily_quota_warning

log = logging.getLogger(__name__)
DEFAULT_TIMEOUT_S = 60.0


@dataclass
class ChainResult:
    data: dict[str, Any]
    provider: str
    warnings: list[str] = field(default_factory=list)
    model: str = ""


class ChainUnavailable(VLMUnavailable):
    """No provider responded; ``warnings`` explains why (one entry per provider)."""

    def __init__(self, message: str, warnings: list[str]) -> None:
        super().__init__(message)
        self.warnings = warnings


ProviderSource = Mapping[str, VLMProvider | Callable[[], VLMProvider]]


class VLMChain:
    def __init__(
        self,
        settings: Settings,
        providers: ProviderSource,
        *,
        limiter: RateLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_outcome: Callable[[str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self._providers: dict[str, Any] = dict(providers)
        self.limiter = limiter
        self.clock = clock
        self.on_outcome = on_outcome

    def _record(self, provider: str, outcome: str) -> None:
        if self.on_outcome is not None:
            self.on_outcome(provider, outcome)

    @property
    def order(self) -> list[str]:
        return self.settings.vlm_chain

    def provider(self, name: str) -> VLMProvider | None:
        """Provider by name; factories (callables without ``generate_json``) are built once."""
        entry = self._providers.get(name)
        if entry is not None and not hasattr(entry, "generate_json"):
            entry = entry()
            self._providers[name] = entry
        return entry

    def _skip_reason(
        self, name: str, provider: VLMProvider, cloud_allowed: bool
    ) -> tuple[str, str] | None:
        if not (provider.is_cloud or name == "gemini"):
            return None
        if not self.settings.gemini_api_key:
            return (f"{name}: GEMINI_API_KEY missing; cloud provider disabled", "skipped")
        if not cloud_allowed:
            return (f"{name}: video has no cloud opt-in (cloud_vlm_allowed=false)", "skipped")
        model = str(getattr(provider, "model", name))
        if self.limiter is not None and self.limiter.day_exhausted(name, model):
            return (daily_quota_warning(name), "rate_limited")
        return None

    def _try_provider(  # noqa: PLR0913, PLR0917
        self,
        name: str,
        provider: VLMProvider,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes],
        remaining: float,
        warnings: list[str],
    ) -> ChainResult | None:
        try:
            data = provider.generate_json(prompt, schema, images, timeout_s=remaining)
        except VLMRateLimited as exc:
            log.warning("vlm %s rate-limited: %s", name, exc)
            warnings.append(str(exc) or f"{name}: rate-limited")
            self._record(name, "rate_limited")
            return None
        except VLMError as exc:
            log.warning("vlm %s failed: %s", name, exc)
            warnings.append(str(exc) or f"{name}: failed")
            self._record(name, "error")
            return None
        self._record(name, "ok")
        return ChainResult(
            data=data, provider=name, warnings=warnings, model=str(getattr(provider, "model", name))
        )

    def run(  # noqa: PLR0913
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        *,
        cloud_allowed: bool = False,
        providers: Sequence[str] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> ChainResult:
        """First valid response in the chain. ``providers`` overrides ``Settings.vlm_chain``;
        ``timeout_s`` is the total budget (each provider gets the remaining time)."""
        warnings: list[str] = []
        deadline = self.clock() + timeout_s
        for name in providers if providers is not None else self.order:
            if name == "none":
                break
            remaining = deadline - self.clock()
            if remaining <= 0:
                warnings.append(f"{name}: timed out ({timeout_s:g} s) before calling")
                self._record(name, "error")
                break
            provider = self.provider(name)
            if provider is None:
                warnings.append(f"{name}: unknown provider")
                self._record(name, "error")
                continue
            skip = self._skip_reason(name, provider, cloud_allowed)
            if skip is not None:
                reason, outcome = skip
                log.info("vlm: %s", reason)
                warnings.append(reason)
                self._record(name, outcome)
                continue
            result = self._try_provider(name, provider, prompt, schema, images, remaining, warnings)
            if result is not None:
                return result
        raise ChainUnavailable("; ".join(warnings) or "no VLM provider available", warnings)
