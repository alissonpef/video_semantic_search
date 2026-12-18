"""Cadeia de provedores VLM (PRD 5.14): ``VLM_PROVIDER_CHAIN``, ex. ``ollama,gemini,none``.

Regras:
- ``none`` encerra a cadeia (sem VLM);
- provedores em nuvem (``is_cloud``) só são elegíveis com ``GEMINI_API_KEY`` **e**
  ``cloud_allowed=True`` (opt-in do vídeo); senão são pulados sem nenhuma chamada;
- com o limite diário local esgotado, o provedor é pulado sem chamada
  (warning ``"gemini: cota diária local esgotada"``);
- ``VLMError`` → warning e próximo provedor; nenhum funcionou → ``VLMUnavailable``.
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
    """Nenhum provedor respondeu; ``warnings`` explica por quê (um item por provedor)."""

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
        """Provedor pelo nome; fábricas (callables sem ``generate_json``) são criadas uma vez."""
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
            return (f"{name}: GEMINI_API_KEY ausente; provedor em nuvem desativado", "skipped")
        if not cloud_allowed:
            return (f"{name}: vídeo sem opt-in de nuvem (cloud_vlm_allowed=false)", "skipped")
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
            log.warning("vlm %s limitado: %s", name, exc)
            warnings.append(str(exc) or f"{name}: limitado")
            self._record(name, "rate_limited")
            return None
        except VLMError as exc:
            log.warning("vlm %s falhou: %s", name, exc)
            warnings.append(str(exc) or f"{name}: falhou")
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
        """Primeira resposta válida da cadeia. ``providers`` substitui ``Settings.vlm_chain``;
        ``timeout_s`` é o orçamento total (cada provedor recebe o tempo que resta)."""
        warnings: list[str] = []
        deadline = self.clock() + timeout_s
        for name in providers if providers is not None else self.order:
            if name == "none":
                break
            remaining = deadline - self.clock()
            if remaining <= 0:
                warnings.append(f"{name}: tempo esgotado ({timeout_s:g} s) antes da chamada")
                self._record(name, "error")
                break
            provider = self.provider(name)
            if provider is None:
                warnings.append(f"{name}: provedor desconhecido")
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
        raise ChainUnavailable("; ".join(warnings) or "nenhum provedor VLM disponível", warnings)
