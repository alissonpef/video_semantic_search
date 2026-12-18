"""Logs estruturados em JSON no stdout (RNF-14)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

# Campos de contexto que, quando passados via ``extra=``, entram no JSON.
CONTEXT_FIELDS = ("job_id", "video_id", "stage", "elapsed_ms")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for field in CONTEXT_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int | str = logging.INFO) -> None:
    """Instala o formatter JSON no logger raiz (idempotente)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_ctrlf", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler._ctrlf = True  # type: ignore[attr-defined]
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)
