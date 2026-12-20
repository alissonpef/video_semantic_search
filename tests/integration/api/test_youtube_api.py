"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import shutil
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from tests.integration.api.conftest import Env

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def test_youtube_disabled_by_default_returns_403(env: Env) -> None:
    res = env.client.post("/videos/youtube", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert res.status_code == 403
    err = res.json()["error"]
    assert err["code"] == "YOUTUBE_DISABLED" and "Upload" in err["hint"]
    assert env.queue.tasks == []


@pytest.fixture
def yt_env(settings: Settings, rt: Runtime) -> Iterator[Env]:
    enabled = settings.model_copy(update={"enable_youtube_ingest": True})
    queue = InlineQueue()
    services = Services(enabled, queue=queue, bus=rt.bus, store=rt.store)
    with TestClient(create_app(enabled, services=services)) as client:
        yield Env(client, queue, rt)


def test_youtube_enabled_enqueues_download_job(yt_env: Env) -> None:
    res = yt_env.client.post(
        "/videos/youtube",
        json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "title": "Aula"},
    )
    body = res.json()
    assert res.status_code == 202 and body["deduplicated"] is False
    task = yt_env.queue.tasks[0]
    assert task.source.value == "youtube" and task.source_ref.endswith("dQw4w9WgXcQ")
    assert task.options.use_youtube_captions is True
    video = yt_env.client.get(f"/videos/{body['video_id']}").json()
    assert video["source"] == "youtube" and video["title"] == "Aula"
    again = yt_env.client.post("/videos/youtube", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert again.status_code == 200 and again.json()["video_id"] == body["video_id"]
    assert len(yt_env.queue.tasks) == 1


def test_youtube_playlist_is_rejected_with_422(yt_env: Env) -> None:
    res = yt_env.client.post(
        "/videos/youtube", json={"url": "https://www.youtube.com/playlist?list=PL123456789"}
    )
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "YOUTUBE_PLAYLIST_NOT_ALLOWED"
    assert yt_env.queue.tasks == []


def test_youtube_rejects_non_urls(yt_env: Env) -> None:
    assert yt_env.client.post("/videos/youtube", json={"url": "isto não é url"}).status_code == 422
