"""Clientes Ollama e Gemini com ``httpx.MockTransport`` (sem rede)."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from ctrlf.vlm.base import VLMRateLimited, VLMUnavailable
from ctrlf.vlm.gemini import GeminiVLM
from ctrlf.vlm.ollama import OllamaVLM
from ctrlf.vlm.ratelimit import MemoryStore, RateLimiter, day_key, pt_day

SCHEMA = {"type": "object", "properties": {"label_pt": {"type": "string"}}}
MODEL = "gemini-3.5-flash-lite"
FALLBACK = "gemini-3.1-flash-lite"


# ------------------------------------------------------------------ ollama
def ollama(handler) -> OllamaVLM:  # type: ignore[no-untyped-def]
    return OllamaVLM("http://ollama:11434/", "qwen3-vl:2b", transport=httpx.MockTransport(handler))


def test_ollama_request_shape_and_parse() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://ollama:11434/api/chat"
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": '{"label_pt": "caneca"}'}}
        )

    out = ollama(handler).generate_json("prompt", SCHEMA, [b"\xff\xd8jpeg"])
    assert out == {"label_pt": "caneca"}
    body = seen[0]
    assert body["model"] == "qwen3-vl:2b" and body["format"] == SCHEMA
    assert body["stream"] is False and body["keep_alive"] == "2m"
    msg = body["messages"][0]
    assert msg["role"] == "user" and msg["content"] == "prompt"
    assert base64.b64decode(msg["images"][0]) == b"\xff\xd8jpeg"


def test_ollama_accepts_fenced_json() -> None:
    content = '```json\n{"label_pt": "faca"}\n```'
    out = ollama(
        lambda r: httpx.Response(200, json={"message": {"content": content}})
    ).generate_json("p", SCHEMA)
    assert out == {"label_pt": "faca"}


@pytest.mark.parametrize(
    ("handler", "match"),
    [
        (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), "connection failed"),
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), "timeout"),
        (
            lambda r: httpx.Response(500, json={"error": "model requires more system memory"}),
            "HTTP 500: model requires more system memory",
        ),
        (lambda r: httpx.Response(404, json={"error": "model not found"}), "HTTP 404"),
        (
            lambda r: httpx.Response(200, json={"message": {"content": "não é json"}}),
            "invalid response",
        ),
        (
            lambda r: httpx.Response(200, json={"message": {"content": "[1, 2]"}}),
            "invalid response",
        ),
    ],
)
def test_ollama_errors_become_unavailable(handler, match: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(VLMUnavailable, match=match):
        ollama(handler).generate_json("p", SCHEMA)


# ------------------------------------------------------------------ gemini
def ok_body(payload: dict) -> dict:
    return {
        "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}], "role": "model"}}]
    }


def gemini(handler, *, limiter: RateLimiter | None = None, sleeps: list | None = None) -> GeminiVLM:  # type: ignore[no-untyped-def]
    return GeminiVLM(
        "secret-key",
        MODEL,
        fallback_model=FALLBACK,
        limiter=limiter,
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else lambda _s: None),
    )


def test_gemini_request_shape() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_body({"label_pt": "garrafa"}))

    assert gemini(handler).generate_json("prompt", SCHEMA, [b"img"]) == {"label_pt": "garrafa"}
    req = seen[0]
    assert str(req.url) == (
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    )
    assert req.headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(req.url)
    body = json.loads(req.content)
    parts = body["contents"][0]["parts"]
    assert parts[0] == {
        "inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b"img").decode()}
    }
    assert parts[1] == {"text": "prompt"}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == SCHEMA


def test_gemini_429_backoff_then_rate_limited() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})

    limiter = RateLimiter(MemoryStore(), rpm=100, rpd=100)
    with pytest.raises(VLMRateLimited, match="429"):
        gemini(handler, limiter=limiter, sleeps=sleeps).generate_json("p", SCHEMA)
    assert sleeps == [2.0, 4.0, 8.0]
    assert len(calls) == 4  # 1 + 3 novas tentativas
    assert limiter.store.get_int(day_key("gemini", MODEL, pt_day())) == 4  # type: ignore[attr-defined]


def test_gemini_backoff_respects_total_timeout() -> None:
    """Regressão: cada tentativa recebia o ``timeout_s`` inteiro e o backoff 2/4/8 s ignorava o
    prazo, então o /identify podia passar muito do limite rígido de 60 s (RNF-15)."""
    now = [100.0]
    sleeps: list[float] = []
    read_timeouts: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        read_timeouts.append(request.extensions["timeout"]["read"])
        now[0] += 1.0  # cada requisição leva 1 s
        return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})

    vlm = GeminiVLM(
        "secret-key",
        MODEL,
        transport=httpx.MockTransport(handler),
        sleep=sleep,
        clock=lambda: now[0],
    )
    with pytest.raises(VLMRateLimited, match="no time left"):
        vlm.generate_json("p", SCHEMA, timeout_s=10.0)
    # t=0: req (1 s) → espera 2 s → t=3: req (1 s) → t=4 + 4 s = 8 < 10 → espera → t=8: req
    # (1 s) → t=9 + 8 s ≥ 10 ⇒ desiste sem dormir nem chamar de novo
    assert sleeps == [2.0, 4.0]
    assert read_timeouts == pytest.approx([10.0, 7.0, 2.0])  # cada tentativa só tem o que resta
    assert now[0] - 100.0 <= 10.0


def test_gemini_429_then_success() -> None:
    responses = [httpx.Response(429), httpx.Response(200, json=ok_body({"a": 1}))]
    sleeps: list[float] = []
    out = gemini(lambda r: responses.pop(0), sleeps=sleeps).generate_json("p", SCHEMA)
    assert out == {"a": 1} and sleeps == [2.0]


def test_gemini_404_uses_fallback_model() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if MODEL in request.url.path:
            return httpx.Response(404, json={"error": {"status": "NOT_FOUND"}})
        return httpx.Response(200, json=ok_body({"b": 2}))

    assert gemini(handler).generate_json("p", SCHEMA) == {"b": 2}
    assert [p.rsplit("/", 1)[1] for p in paths] == [
        f"{MODEL}:generateContent",
        f"{FALLBACK}:generateContent",
    ]


def test_gemini_daily_quota_blocks_before_any_request() -> None:
    requests: list[httpx.Request] = []
    store = MemoryStore()
    store.set_int(day_key("gemini", MODEL, pt_day()), 150, 3600)
    limiter = RateLimiter(store, rpm=5, rpd=150)
    with pytest.raises(VLMRateLimited, match="local daily quota exhausted"):
        gemini(lambda r: requests.append(r) or httpx.Response(200), limiter=limiter).generate_json(
            "p", SCHEMA
        )
    assert requests == []


@pytest.mark.parametrize(
    ("response", "match"),
    [
        (httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED"}}), "PERMISSION_DENIED"),
        (httpx.Response(200, json={"candidates": []}), "invalid response"),
        (httpx.Response(503, text="unavailable"), "HTTP 503"),
    ],
)
def test_gemini_errors_become_unavailable(response: httpx.Response, match: str) -> None:
    with pytest.raises(VLMUnavailable, match=match):
        gemini(lambda r: response).generate_json("p", SCHEMA)


def test_gemini_repr_hides_key() -> None:
    assert "secret-key" not in repr(gemini(lambda r: httpx.Response(200)))
