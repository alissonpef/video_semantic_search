"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time

import pytest

from ctrlf.api.sse import event_stream, format_event
from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo
from ctrlf.db.sqlite import connect
from ctrlf.schemas.jobs import JobStatus
from tests.integration.api.conftest import Env
from tests.integration.conftest import enqueue

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def _sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        if lines and lines[0].startswith("event:"):
            out.append((lines[0][7:], json.loads(lines[1][6:])))
    return out


def test_sse_streams_progress_then_done(env: Env) -> None:
    """RF-06: ao menos 3 eventos ``progress`` e 1 ``done``; o worker roda em outra thread."""
    job_id = env.upload().json()["job_id"]
    worker = threading.Timer(0.3, env.index)  # o estado inicial já foi emitido (queued)
    worker.start()
    with env.client.stream("GET", f"/jobs/{job_id}/events") as res:
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        text = "".join(res.iter_text())
    worker.join()
    events = _sse_events(text)
    kinds = [k for k, _ in events]
    assert kinds.count("progress") >= 3 and kinds.count("done") == 1 and kinds[-1] == "done"
    assert all(d["job_id"] == job_id for _, d in events)
    assert events[-1][1] == {"job_id": job_id, "status": "succeeded", "progress": 1.0}
    progress = [d["progress"] for k, d in events if k == "progress"]
    assert progress == sorted(progress)
    assert {"stage", "stage_progress", "message"} <= set(events[1][1])


def test_sse_wire_format_matches_the_contract_exactly() -> None:
    """Regressão: o PRD 5.7 fixa o formato exato (JSON compacto, sem espaços após ``:``/``,``)."""

    data = {"job_id": "job_ab12cd34ef56", "status": "succeeded", "progress": 1.0}
    assert format_event("done", data) == (
        'event: done\ndata: {"job_id":"job_ab12cd34ef56","status":"succeeded","progress":1.0}\n\n'
    )
    assert format_event("progress", {"message": "ação"}).endswith('{"message":"ação"}\n\n')


def test_sse_on_finished_job_emits_done_immediately(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    with env.client.stream("GET", f"/jobs/{first['job_id']}/events") as res:
        text = "".join(res.iter_text())
    assert text.startswith("event: done\ndata: {")
    assert _sse_events(text) == [
        ("done", {"job_id": first["job_id"], "status": "succeeded", "progress": 1.0})
    ]


def test_sse_falls_back_to_sqlite_polling_without_bus(
    settings: Settings, db: sqlite3.Connection
) -> None:
    """Sem Redis/barramento o stream continua pelo SQLite e emite heartbeat nos silêncios."""
    conn = db
    task, _ = enqueue(settings, conn)
    jobs = JobRepo(conn)

    def advance() -> None:
        time.sleep(0.25)
        jobs.start(task.job_id)
        jobs.set_progress(task.job_id, stage=None, stage_progress=0.5, progress=0.4, message="x")
        time.sleep(0.5)
        jobs.finish(task.job_id, JobStatus.SUCCEEDED)

    t = threading.Thread(target=advance)
    t.start()
    chunks = list(
        event_stream(
            lambda: connect(settings.sqlite_path),  # type: ignore[arg-type]
            None,
            task.job_id,
            poll_s=0.05,
            heartbeat_s=0.1,
        )
    )
    t.join()
    assert chunks[0].startswith("event: progress") and chunks[-1].startswith("event: done")
    assert any(c == ": heartbeat\n\n" for c in chunks)
    assert any('"progress":0.4' in c for c in chunks)


def test_sse_survives_broken_bus_subscription(settings: Settings, db: sqlite3.Connection) -> None:
    class BrokenBus:
        def subscribe(self, job_id: str):  # type: ignore[no-untyped-def]
            raise ConnectionError("redis fora")

    conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
    task, _ = enqueue(settings, conn)
    JobRepo(conn).finish(
        task.job_id, __import__("ctrlf.schemas.jobs", fromlist=["x"]).JobStatus.FAILED
    )
    chunks = list(event_stream(lambda: connect(settings.sqlite_path), BrokenBus(), task.job_id))  # type: ignore[arg-type]
    assert len(chunks) == 1 and chunks[0].startswith("event: done") and '"failed"' in chunks[0]
