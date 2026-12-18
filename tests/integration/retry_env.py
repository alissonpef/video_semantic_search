"""Ambiente de API + fila inline para os testes de retry/cancel/métricas (fakes, sem Redis)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.sqlite import connect
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from ctrlf.schemas.tasks import IndexVideoTask
from tests.integration.conftest import VIDEO


class JobsEnv:
    """``fail_at`` vale só para a próxima execução (injeção de falha de uma vez)."""

    def __init__(self, settings: Settings, rt: Runtime) -> None:
        self.settings, self.rt = settings, rt
        self.fail_at: str = ""
        self.statuses: list[str] = []
        self.queue = InlineQueue(self._run)
        services = Services(settings, queue=self.queue, bus=rt.bus, store=rt.store)
        self.services = services
        self.client: TestClient

    def _run(self, task: IndexVideoTask) -> None:
        fail_at, self.fail_at = self.fail_at, ""
        conn = connect(self.settings.sqlite_path)  # type: ignore[arg-type]
        try:
            self.statuses.append(execute(self.rt, task, conn, fail_at=fail_at).value)
        finally:
            conn.close()

    def upload(self, path: Path = VIDEO) -> dict[str, Any]:
        with path.open("rb") as fh:
            res = self.client.post("/videos/upload", files={"file": (path.name, fh, "video/mp4")})
        assert res.status_code == 202, res.text
        return dict(res.json())

    def job(self, job_id: str) -> dict[str, Any]:
        return dict(self.client.get(f"/jobs/{job_id}").json())

    def video(self, video_id: str) -> dict[str, Any]:
        return dict(self.client.get(f"/videos/{video_id}").json())

    def db(self) -> sqlite3.Connection:
        return connect(self.settings.sqlite_path)  # type: ignore[arg-type]

    def published(self, job_id: str, event: str) -> list[dict[str, Any]]:
        bus: Any = self.rt.bus
        return [d for j, e, d in bus.published if j == job_id and e == event]


@pytest.fixture(name="jobs_env")
def jobs_env_fixture(settings: Settings, rt: Runtime) -> Iterator[JobsEnv]:
    env = JobsEnv(settings, rt)
    with TestClient(create_app(settings, services=env.services)) as client:
        env.client = client
        yield env
