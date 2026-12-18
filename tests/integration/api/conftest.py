"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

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

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


class Env:
    def __init__(self, client: TestClient, queue: InlineQueue, rt: Runtime) -> None:
        self.client, self.queue, self.rt = client, queue, rt

    def upload(self, path: Path = VIDEO, name: str | None = None, **form: str):  # type: ignore[no-untyped-def]
        with path.open("rb") as fh:
            return self.client.post(
                "/videos/upload", files={"file": (name or path.name, fh, "video/mp4")}, data=form
            )

    def index(self) -> int:
        return self.queue.run_pending()


@pytest.fixture
def env(settings: Settings, rt: Runtime) -> Iterator[Env]:
    def run(task: IndexVideoTask) -> None:
        conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
        try:
            execute(rt, task, conn)
        finally:
            conn.close()

    queue = InlineQueue(run)
    services = Services(settings, queue=queue, bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, services=services)) as client:
        yield Env(client, queue, rt)


@pytest.fixture
def indexed(env: Env) -> tuple[Env, dict[str, str]]:
    res = env.upload()
    assert res.status_code == 202, res.text
    env.index()
    return env, res.json()
