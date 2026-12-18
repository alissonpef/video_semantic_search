"""Cadeia VLM (PRD 5.14): ordem, ``none``, política de dados e fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
import pytest

from ctrlf.config import Settings
from ctrlf.vlm import ChainResult, VLMChain, get_vlm_chain
from ctrlf.vlm.base import VLMUnavailable
from ctrlf.vlm.fake import FakeVLM
from ctrlf.vlm.gemini import GeminiVLM
from ctrlf.vlm.ratelimit import MemoryStore, RateLimiter


class Failing:
    is_cloud = False

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        timeout_s: float = 60,
    ) -> dict[str, Any]:
        self.calls += 1
        raise VLMUnavailable(f"{self.name}: sem conexão")


def make(settings: Settings, chain: str, **update: Any) -> Settings:
    return settings.model_copy(update={"vlm_provider_chain": chain, **update})


def test_gemini_never_called_without_optin(settings: Settings) -> None:
    """Gemini na cadeia, mas sem opt-in do vídeo OU sem chave → zero chamadas (RNF-09)."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={})

    limiter = RateLimiter(MemoryStore(), rpm=5, rpd=150)
    for api_key, cloud_allowed in (("test-key", False), ("", True), ("", False)):
        s = make(settings, "gemini,ollama,none", gemini_api_key=api_key)
        fake_gemini = FakeVLM({"a": 1}, name="gemini", is_cloud=True)
        real_gemini = GeminiVLM(
            api_key, s.gemini_model, limiter=limiter, transport=httpx.MockTransport(handler)
        )
        ollama = FakeVLM({"a": 2}, name="ollama")
        for gemini in (fake_gemini, real_gemini):
            chain = get_vlm_chain(
                s, providers={"gemini": gemini, "ollama": ollama}, limiter=limiter
            )
            result = chain.run("p", {}, [b"jpeg"], cloud_allowed=cloud_allowed)
            assert result.provider == "ollama"
            assert any(w.startswith("gemini:") for w in result.warnings)
        assert fake_gemini.calls == []
    assert requests == []  # nenhuma requisição HTTP ao Google


def test_gemini_called_with_key_and_optin(settings: Settings) -> None:
    s = make(settings, "gemini,ollama,none", gemini_api_key="k")
    gemini = FakeVLM({"a": 1}, name="gemini", is_cloud=True)
    chain = get_vlm_chain(s, providers={"gemini": gemini, "ollama": FakeVLM({}, name="ollama")})
    result = chain.run("p", {}, cloud_allowed=True)
    assert isinstance(result, ChainResult)
    assert result.provider == "gemini" and result.data == {"a": 1} and result.warnings == []
    assert len(gemini.calls) == 1


def test_chain_falls_back_on_vlm_error(settings: Settings) -> None:
    failing = Failing("ollama")
    gemini = FakeVLM({"ok": 1}, name="gemini", is_cloud=True)
    s = make(settings, "ollama,gemini,none", gemini_api_key="k")
    chain = get_vlm_chain(s, providers={"ollama": failing, "gemini": gemini})
    result = chain.run("p", {}, cloud_allowed=True)
    assert result.provider == "gemini"
    assert result.warnings == ["ollama: sem conexão"]
    assert failing.calls == 1


def test_none_stops_the_chain(settings: Settings) -> None:
    ollama = FakeVLM({"x": 1}, name="ollama")
    chain = get_vlm_chain(make(settings, "none,ollama"), providers={"ollama": ollama})
    with pytest.raises(VLMUnavailable):
        chain.run("p", {})
    assert ollama.calls == []


def test_all_fail_raises_with_warnings(settings: Settings) -> None:
    chain = get_vlm_chain(make(settings, "ollama,none"), providers={"ollama": Failing("ollama")})
    with pytest.raises(VLMUnavailable) as err:
        chain.run("p", {})
    assert err.value.warnings == ["ollama: sem conexão"]  # type: ignore[attr-defined]


def test_providers_override_and_lazy_factories(settings: Settings) -> None:
    built: list[str] = []

    def factory() -> FakeVLM:
        built.append("ollama")
        return FakeVLM({"y": 1}, name="ollama")

    chain = VLMChain(make(settings, "gemini,none"), {"ollama": factory})
    assert built == []
    result = chain.run("p", {}, providers=["ollama"])
    assert result.provider == "ollama" and built == ["ollama"]
    chain.run("p", {}, providers=["ollama"])
    assert built == ["ollama"]  # fábrica chamada uma vez


def test_fake_mode_chain_uses_fake_vlm(settings: Settings) -> None:
    chain = get_vlm_chain(settings)  # CTRLF_FAKE_MODELS=1 na fixture
    result = chain.run("p", {})
    assert result.provider == "ollama" and result.data == {}
