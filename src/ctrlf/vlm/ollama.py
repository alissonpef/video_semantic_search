"""Provedor Ollama local: ``POST {OLLAMA_BASE_URL}/api/chat`` com saída restrita a JSON schema.

Contrato verificado em https://docs.ollama.com/api/chat: ``messages[].images`` (base64),
``format`` (``"json"`` ou um JSON schema), ``stream=false``, ``keep_alive`` e a resposta em
``message.content``. Qualquer falha (conexão, timeout, modelo ausente, OOM/5xx, JSON inválido)
vira ``VLMUnavailable`` e a cadeia passa para o próximo provedor.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

import httpx

from ctrlf.vlm.base import VLMUnavailable

log = logging.getLogger(__name__)
KEEP_ALIVE = "2m"


def parse_json_object(text: str) -> dict[str, Any]:
    """Converte o texto do modelo em objeto JSON (tolera cercas de código ```json)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned[4:] if cleaned.lower().startswith("json") else cleaned
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise TypeError("a resposta não é um objeto JSON")
    return data


class OllamaVLM:
    name = "ollama"
    is_cloud = False

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        transport: httpx.BaseTransport | None = None,
        keep_alive: str = KEEP_ALIVE,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self._transport = transport

    def _payload(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes]
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        return {
            "model": self.model,
            "messages": [message],
            "format": schema,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0},
        }

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        timeout_s: float = 60,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        try:
            with httpx.Client(transport=self._transport, timeout=timeout_s) as client:
                response = client.post(url, json=self._payload(prompt, schema, images))
        except httpx.TimeoutException as exc:
            raise VLMUnavailable(f"ollama: timeout após {timeout_s:g} s") from exc
        except httpx.HTTPError as exc:
            raise VLMUnavailable(f"ollama: sem conexão ({type(exc).__name__})") from exc
        if response.status_code != HTTPStatus.OK:
            detail = _error_text(response)
            raise VLMUnavailable(f"ollama: HTTP {response.status_code}: {detail}")
        try:
            content = response.json()["message"]["content"]
            return parse_json_object(content)
        except (KeyError, TypeError, ValueError) as exc:
            raise VLMUnavailable(f"ollama: resposta inválida ({type(exc).__name__})") from exc


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
        text = body.get("error") if isinstance(body, dict) else None
    except ValueError:
        text = None
    return str(text or response.text)[:200]
