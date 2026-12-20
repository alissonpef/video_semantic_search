"""Rate limiting dos provedores em nuvem (PRD 5.14, RNF-08).

Token bucket por ``(provider, model)``: ``rl:{provider}:{model}:min`` (capacidade ``GEMINI_RPM``,
recarga contínua de ``RPM/60`` fichas por segundo) e contador diário
``rl:{provider}:{model}:day:{YYYY-MM-DD}`` no fuso America/Los_Angeles (reset do RPD do Gemini),
com TTL de 48 h. O limite diário é checado **antes** da chamada: esgotado → nenhuma requisição.

O estado mora num ``RateStore``: Redis em produção (compartilhado entre API e worker, script Lua
atômico) e ``MemoryStore`` nos testes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from ctrlf.vlm.base import VLMRateLimited, VLMUnavailable

log = logging.getLogger(__name__)

PACIFIC = ZoneInfo("America/Los_Angeles")
DAY_TTL_S = 48 * 3600
MINUTE_TTL_S = 300


def daily_quota_warning(provider: str) -> str:
    return f"{provider}: cota diária local esgotada"


def pt_day(now: float | None = None) -> str:
    """Data ``YYYY-MM-DD`` no fuso do Pacífico para o instante ``now`` (epoch, s)."""
    instant = datetime.fromtimestamp(time.time() if now is None else now, tz=UTC)
    return instant.astimezone(PACIFIC).strftime("%Y-%m-%d")


def minute_key(provider: str, model: str) -> str:
    return f"rl:{provider}:{model}:min"


def day_key(provider: str, model: str, day: str) -> str:
    return f"rl:{provider}:{model}:day:{day}"


class RateStore(Protocol):
    def get_int(self, key: str) -> int:
        """Valor inteiro da chave (0 se ausente/expirada)."""
        ...

    def incr(self, key: str, ttl_s: int) -> int:
        """Incrementa e devolve o novo valor; o TTL é aplicado na criação da chave."""
        ...

    def take_token(
        self, key: str, capacity: float, refill_per_s: float, now: float, ttl_s: int
    ) -> bool:
        """Tenta consumir uma ficha do balde (atômico)."""
        ...


class MemoryStore:
    """Implementação em memória (testes e uso sem Redis); expira chaves pelo relógio dado."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._data: dict[str, tuple[Any, float]] = {}
        self._lock = threading.Lock()

    def _live(self, key: str) -> Any:
        item = self._data.get(key)
        if item is None or item[1] <= self.clock():
            self._data.pop(key, None)
            return None
        return item[0]

    def ttl(self, key: str) -> float | None:
        with self._lock:
            return self._data[key][1] - self.clock() if self._live(key) is not None else None

    def set_int(self, key: str, value: int, ttl_s: int) -> None:
        with self._lock:
            self._data[key] = (value, self.clock() + ttl_s)

    def get_int(self, key: str) -> int:
        with self._lock:
            value = self._live(key)
            return int(value) if isinstance(value, int) else 0

    def incr(self, key: str, ttl_s: int) -> int:
        with self._lock:
            value = self._live(key)
            if value is None:
                self._data[key] = (1, self.clock() + ttl_s)
                return 1
            self._data[key] = (int(value) + 1, self._data[key][1])
            return int(value) + 1

    def take_token(
        self, key: str, capacity: float, refill_per_s: float, now: float, ttl_s: int
    ) -> bool:
        with self._lock:
            state = self._live(key)
            tokens, ts = state if isinstance(state, tuple) else (capacity, now)
            tokens = min(capacity, tokens + max(0.0, now - ts) * refill_per_s)
            ok = tokens >= 1
            if ok:
                tokens -= 1
            self._data[key] = ((tokens, now), self.clock() + ttl_s)
            return ok


_RATE_LIMIT_SCRIPT = """
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local data = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts = tonumber(data[2])
if tokens == nil or ts == nil then tokens = cap; ts = now end
tokens = math.min(cap, tokens + math.max(0, now - ts) * rate)
local ok = 0
if tokens >= 1 then tokens = tokens - 1; ok = 1 end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], ttl)
return ok
"""


class RedisStore:
    """``RateStore`` no Redis: contadores com ``INCR``+``EXPIRE`` e balde via script Lua."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self._bucket = client.register_script(_RATE_LIMIT_SCRIPT)

    @classmethod
    def from_url(cls, url: str) -> RedisStore:
        from redis import Redis  # noqa: PLC0415

        return cls(Redis.from_url(url, socket_connect_timeout=1.0, socket_timeout=1.0))

    def get_int(self, key: str) -> int:
        value = self.client.get(key)
        return int(value) if value is not None else 0

    def incr(self, key: str, ttl_s: int) -> int:
        pipe = self.client.pipeline()
        pipe.incr(key)
        pipe.expire(key, ttl_s, nx=True)
        value, _ = pipe.execute()
        return int(value)

    def take_token(
        self, key: str, capacity: float, refill_per_s: float, now: float, ttl_s: int
    ) -> bool:
        return bool(self._bucket(keys=[key], args=[capacity, refill_per_s, now, ttl_s]))


class UsageRecorder(Protocol):
    def add_request(self, day: str, provider: str, model: str) -> None: ...

    def add_429(self, day: str, provider: str, model: str) -> None: ...


class RateLimiter:
    """Limites RPM/RPD por ``(provider, model)``; espelha os contadores em ``vlm_usage``."""

    def __init__(
        self,
        store: RateStore,
        *,
        rpm: int,
        rpd: int,
        usage: UsageRecorder | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.rpm, self.rpd = store, rpm, rpd
        self.usage = usage
        self.clock = clock

    def _day_key(self, provider: str, model: str) -> tuple[str, str]:
        day = pt_day(self.clock())
        return day, day_key(provider, model, day)

    def day_exhausted(self, provider: str, model: str) -> bool:
        """Checagem prévia (sem consumir). Falha do store conta como esgotado (fail-closed)."""
        try:
            _, key = self._day_key(provider, model)
            return self.store.get_int(key) >= self.rpd
        except Exception as exc:  # noqa: BLE001 - fail-closed se store falhar
            log.warning("limitador indisponível (%s); %s pulado", type(exc).__name__, provider)
            return True

    def _reserve_quota(self, key: str, provider: str, model: str) -> None:
        if self.store.get_int(key) >= self.rpd:
            raise VLMRateLimited(daily_quota_warning(provider))
        if not self.store.take_token(
            minute_key(provider, model), self.rpm, self.rpm / 60.0, self.clock(), MINUTE_TTL_S
        ):
            raise VLMRateLimited(f"{provider}: limite local por minuto atingido")
        if self.store.incr(key, DAY_TTL_S) > self.rpd:  # corrida entre processos
            raise VLMRateLimited(daily_quota_warning(provider))

    def acquire(self, provider: str, model: str) -> None:
        """Reserva uma requisição; levanta ``VLMRateLimited`` sem chamar nada se não houver cota."""
        try:
            day, key = self._day_key(provider, model)
            self._reserve_quota(key, provider, model)
        except VLMRateLimited:
            raise
        except Exception as exc:
            raise VLMUnavailable(
                f"{provider}: limitador indisponível ({type(exc).__name__})"
            ) from exc
        self._record("add_request", day, provider, model)

    def record_429(self, provider: str, model: str) -> None:
        self._record("add_429", pt_day(self.clock()), provider, model)

    def _record(self, method: str, day: str, provider: str, model: str) -> None:
        if self.usage is None:
            return
        try:
            getattr(self.usage, method)(day, provider, model)
        except Exception as exc:  # noqa: BLE001 - telemetria não pode derrubar a chamada
            log.warning("falha ao gravar vlm_usage: %s", exc)
