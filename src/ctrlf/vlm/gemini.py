"""Gemini provider (per-video opt-in, PRD 5.14) via REST ``generateContent`` with httpx.

Contract verified against the official docs (2026-12-14):
- endpoint ``POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent``
  with header ``x-goog-api-key``;
- image part ``{"inline_data": {"mime_type": "image/jpeg", "data": <base64>}}``;
- structured output via ``generationConfig.responseMimeType = "application/json"`` and
  ``generationConfig.responseJsonSchema`` (JSON Schema); text in
  ``candidates[0].content.parts[].text``;
- model IDs ``gemini-3.5-flash-lite`` (default) and ``gemini-3.1-flash-lite`` (fallback).

Every HTTP attempt goes through ``RateLimiter`` (local RPM/RPD). HTTP 429 -> backoff 2/4/8 s
(at most 3 retries), then ``VLMRateLimited``. HTTP 404 on the default model (deprecated model)
-> tries ``GEMINI_FALLBACK_MODEL`` once.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Callable, Sequence
from http import HTTPStatus
from typing import Any

import httpx

from ctrlf.vlm.base import VLMRateLimited, VLMUnavailable
from ctrlf.vlm.ollama import parse_json_object
from ctrlf.vlm.ratelimit import RateLimiter

log = logging.getLogger(__name__)
API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
BACKOFF_S = (2.0, 4.0, 8.0)


class GeminiVLM:
    name = "gemini"
    is_cloud = True

    def __init__(  # noqa: PLR0913
        self,
        api_key: str,
        model: str,
        *,
        fallback_model: str | None = None,
        limiter: RateLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        api_root: str = API_ROOT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.fallback_model = fallback_model if fallback_model != model else None
        self.limiter = limiter
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self.api_root = api_root.rstrip("/")

    def __repr__(self) -> str:  # never expose the API key in logs
        return f"GeminiVLM(model={self.model!r})"

    @staticmethod
    def payload(prompt: str, schema: dict[str, Any], images: Sequence[bytes]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img).decode()}}
            for img in images
        ]
        parts.append({"text": prompt})
        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                "temperature": 0,
            },
        }

    def _handle_429(self, model: str, retries_429: int, deadline: float, timeout_s: float) -> int:
        if self.limiter is not None:
            self.limiter.record_429(self.name, model)
        if retries_429 >= len(BACKOFF_S):
            raise VLMRateLimited("gemini: HTTP 429 after 3 retries")
        if self._clock() + BACKOFF_S[retries_429] >= deadline:
            raise VLMRateLimited(f"gemini: HTTP 429 and no time left to retry ({timeout_s:g} s)")
        log.warning("gemini 429; retrying in %.0f s", BACKOFF_S[retries_429])
        self._sleep(BACKOFF_S[retries_429])
        return retries_429 + 1

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        timeout_s: float = 60,
    ) -> dict[str, Any]:
        """``timeout_s`` is the **total** budget (attempts + backoff waits), not per
        request: the chain passes the remaining /identify deadline (RNF-15)."""
        if not self._api_key:
            raise VLMUnavailable("gemini: GEMINI_API_KEY missing")
        body = self.payload(prompt, schema, images)
        model, retries_429, tried_fallback = self.model, 0, False
        deadline = self._clock() + timeout_s
        with httpx.Client(transport=self._transport, timeout=timeout_s) as client:
            while True:
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise VLMUnavailable(f"gemini: timeout after {timeout_s:g} s")
                if self.limiter is not None:
                    self.limiter.acquire(self.name, model)
                response = self._post(client, model, body, remaining)
                if response.status_code == HTTPStatus.OK:
                    return _parse(response)
                if response.status_code == HTTPStatus.TOO_MANY_REQUESTS:
                    retries_429 = self._handle_429(model, retries_429, deadline, timeout_s)
                    continue
                if (
                    response.status_code == HTTPStatus.NOT_FOUND
                    and self.fallback_model
                    and not tried_fallback
                ):
                    log.warning(
                        "gemini: model %s unavailable; falling back to %s",
                        model,
                        self.fallback_model,
                    )
                    model, tried_fallback = self.fallback_model, True
                    continue
                raise VLMUnavailable(f"gemini: HTTP {response.status_code}: {_status(response)}")

    def _post(
        self, client: httpx.Client, model: str, body: dict[str, Any], timeout_s: float
    ) -> httpx.Response:
        url = f"{self.api_root}/models/{model}:generateContent"
        try:
            return client.post(
                url, json=body, headers={"x-goog-api-key": self._api_key}, timeout=timeout_s
            )
        except httpx.TimeoutException as exc:
            raise VLMUnavailable(f"gemini: timeout after {timeout_s:g} s") from exc
        except httpx.HTTPError as exc:
            raise VLMUnavailable(f"gemini: connection failed ({type(exc).__name__})") from exc


def _parse(response: httpx.Response) -> dict[str, Any]:
    try:
        parts = response.json()["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return parse_json_object(text)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise VLMUnavailable(f"gemini: invalid response ({type(exc).__name__})") from exc


def _status(response: httpx.Response) -> str:
    """Only error ``status``/``message`` (body never contains the key, truncated anyway)."""
    try:
        error = response.json().get("error", {})
        return str(error.get("status") or error.get("message") or "")[:200]
    except (ValueError, AttributeError):
        return response.text[:200]
