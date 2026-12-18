from __future__ import annotations

import json
import logging

from ctrlf.logging import JsonFormatter, configure_logging


def record(**extra: object) -> logging.LogRecord:
    rec = logging.LogRecord("ctrlf.test", logging.INFO, __file__, 1, "olá %s", ("mundo",), None)
    for key, value in extra.items():
        setattr(rec, key, value)
    return rec


def test_formatter_emits_json_with_context_fields() -> None:
    line = JsonFormatter().format(
        record(job_id="job_1", video_id="vid_1", stage="frames", elapsed_ms=12.5)
    )
    data = json.loads(line)
    assert data["msg"] == "olá mundo"
    assert data["level"] == "INFO"
    assert (data["job_id"], data["video_id"], data["stage"], data["elapsed_ms"]) == (
        "job_1",
        "vid_1",
        "frames",
        12.5,
    )


def test_formatter_omits_absent_context() -> None:
    data = json.loads(JsonFormatter().format(record()))
    assert "job_id" not in data


def test_configure_logging_is_idempotent() -> None:
    configure_logging()
    configure_logging()
    ours = [h for h in logging.getLogger().handlers if getattr(h, "_ctrlf", False)]
    assert len(ours) == 1
