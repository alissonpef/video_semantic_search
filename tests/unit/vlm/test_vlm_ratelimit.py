"""Rate limiting local do Gemini (PRD 5.14, RNF-08)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from ctrlf.config import Settings
from ctrlf.db.repo_identify import VlmUsageRepo
from ctrlf.vlm import get_vlm_chain
from ctrlf.vlm.base import VLMRateLimited, VLMUnavailable
from ctrlf.vlm.fake import FakeVLM
from ctrlf.vlm.ratelimit import (
    DAY_TTL_S,
    MemoryStore,
    RateLimiter,
    day_key,
    minute_key,
    pt_day,
)

MODEL = "gemini-3.5-flash-lite"


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def ts(iso: str, tz: str = "UTC") -> float:
    return datetime.fromisoformat(iso).replace(tzinfo=ZoneInfo(tz)).timestamp()


def test_pt_day_uses_pacific_time() -> None:
    # 2026-12-14 07:59 UTC = 2026-12-13 23:59 em Los Angeles (PST, UTC-8)
    assert pt_day(ts("2026-12-14T07:59:00")) == "2026-12-13"
    assert pt_day(ts("2026-12-14T08:00:00")) == "2026-12-14"
    # horário de verão (PDT, UTC-7)
    assert pt_day(ts("2026-07-01T06:59:00")) == "2026-06-30"


def test_key_names_follow_contract() -> None:
    assert minute_key("gemini", MODEL) == f"rl:gemini:{MODEL}:min"
    assert day_key("gemini", MODEL, "2026-12-13") == f"rl:gemini:{MODEL}:day:2026-12-13"


def test_minute_bucket_refills(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clock = Clock(ts("2026-12-14T12:00:00"))
    limiter = RateLimiter(MemoryStore(clock), rpm=2, rpd=100, clock=clock)
    limiter.acquire("gemini", MODEL)
    limiter.acquire("gemini", MODEL)
    with pytest.raises(VLMRateLimited, match="per-minute"):
        limiter.acquire("gemini", MODEL)
    clock.t += 30  # 2 RPM => 1 ficha a cada 30 s
    limiter.acquire("gemini", MODEL)


def test_daily_counter_ttl_and_usage_table(settings: Settings, db) -> None:  # type: ignore[no-untyped-def]
    clock = Clock(ts("2026-12-14T12:00:00"))
    store = MemoryStore(clock)
    assert settings.sqlite_path is not None
    usage = VlmUsageRepo(settings.sqlite_path)
    limiter = RateLimiter(store, rpm=10, rpd=2, usage=usage, clock=clock)
    limiter.acquire("gemini", MODEL)
    limiter.acquire("gemini", MODEL)
    day = pt_day(clock.t)
    key = day_key("gemini", MODEL, day)
    assert store.get_int(key) == 2
    assert store.ttl(key) == pytest.approx(DAY_TTL_S)
    with pytest.raises(VLMRateLimited, match="local daily quota exhausted"):
        limiter.acquire("gemini", MODEL)
    limiter.record_429("gemini", MODEL)
    assert usage.get(day, "gemini", MODEL) == (2, 1)


def test_limiter_fails_closed_when_store_is_down() -> None:
    class Broken:
        def get_int(self, key: str) -> int:
            raise ConnectionError("redis fora")

    limiter = RateLimiter(Broken(), rpm=5, rpd=150)  # type: ignore[arg-type]
    assert limiter.day_exhausted("gemini", MODEL) is True
    with pytest.raises(VLMUnavailable, match="rate limiter unavailable"):
        limiter.acquire("gemini", MODEL)


def test_ratelimit_rpd_blocks(settings: Settings) -> None:
    """RPD local esgotado → o provedor é pulado sem NENHUMA chamada (PRD 5.14)."""
    settings = settings.model_copy(
        update={"gemini_api_key": "test-key", "vlm_provider_chain": "gemini,none", "gemini_rpd": 3}
    )
    clock = Clock(ts("2026-12-14T12:00:00"))
    store = MemoryStore(clock)
    store.set_int(day_key("gemini", MODEL, pt_day(clock.t)), 3, DAY_TTL_S)
    limiter = RateLimiter(store, rpm=5, rpd=3, clock=clock)
    gemini = FakeVLM({"ok": True}, name="gemini", is_cloud=True)
    gemini.model = MODEL  # type: ignore[attr-defined]
    chain = get_vlm_chain(settings, providers={"gemini": gemini}, limiter=limiter)
    with pytest.raises(VLMUnavailable) as err:
        chain.run("p", {"type": "object"}, cloud_allowed=True)
    assert gemini.calls == []
    assert "gemini: local daily quota exhausted" in err.value.warnings  # type: ignore[attr-defined]


def test_ratelimit_rpd_falls_back_to_ollama(settings: Settings) -> None:
    settings = settings.model_copy(
        update={"gemini_api_key": "k", "vlm_provider_chain": "gemini,ollama,none"}
    )
    clock = Clock(ts("2026-12-14T12:00:00"))
    store = MemoryStore(clock)
    store.set_int(day_key("gemini", "gemini", pt_day(clock.t)), 150, DAY_TTL_S)
    limiter = RateLimiter(store, rpm=5, rpd=150, clock=clock)
    gemini = FakeVLM({"x": 1}, name="gemini", is_cloud=True)
    ollama = FakeVLM({"x": 2}, name="ollama")
    chain = get_vlm_chain(settings, providers={"gemini": gemini, "ollama": ollama}, limiter=limiter)
    result = chain.run("p", {}, cloud_allowed=True)
    assert result.provider == "ollama" and result.data == {"x": 2}
    assert result.warnings == ["gemini: local daily quota exhausted"]
    assert gemini.calls == []
