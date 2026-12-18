"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.routes import health, videos
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from ctrlf.schemas.tasks import IndexVideoTask
from tests.integration.api.conftest import Env
from tests.integration.conftest import VIDEO

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def test_upload_returns_202_and_pipeline_succeeds(env: Env) -> None:
    res = env.upload(options=json.dumps({"license": "own", "title": "Aula 1"}))
    body = res.json()
    assert res.status_code == 202
    assert body["video_id"].startswith("vid_") and body["job_id"].startswith("job_")
    assert body["deduplicated"] is False
    assert body["status_url"] == f"/jobs/{body['job_id']}"
    assert body["events_url"] == f"/jobs/{body['job_id']}/events"
    queued = env.client.get(body["status_url"]).json()
    assert queued["status"] == "queued" and queued["progress"] == 0.0
    assert env.index() == 1
    job = env.client.get(body["status_url"]).json()
    assert job["status"] == "succeeded" and job["progress"] == 1.0
    video = env.client.get(f"/videos/{body['video_id']}").json()
    assert video["status"] == "ready" and video["title"] == "Aula 1" and video["license"] == "own"
    assert video["source_ref"] == VIDEO.name  # nome original; nunca o caminho interno
    assert video["n_scenes"] == 3 and video["n_segments"] == 3 and video["duration_s"] > 11


def test_upload_title_defaults_to_file_stem(env: Env) -> None:
    vid = env.upload(name="minha_aula.mp4").json()["video_id"]
    assert env.client.get(f"/videos/{vid}").json()["title"] == "minha_aula"


def test_upload_same_file_is_deduplicated_with_200(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    res = env.upload()
    assert res.status_code == 200
    body = res.json()
    assert body["deduplicated"] is True and body["video_id"] == first["video_id"]
    assert body["job_id"] is None and body["status_url"] == f"/videos/{first['video_id']}"
    assert env.queue.tasks == []
    assert len(env.client.get("/videos").json()) == 1
    assert list(env.rt.settings.incoming_dir.glob("*")) == []  # nada sobrou da cópia


def test_upload_dedup_while_indexing_returns_running_job(env: Env) -> None:
    first = env.upload().json()
    again = env.upload()
    assert again.status_code == 200 and again.json()["job_id"] == first["job_id"]


def test_concurrent_identical_uploads_collapse_into_one_video(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrida de dedup: os dois uploads passam pela checagem de sha256 antes de qualquer
    INSERT; o UNIQUE(sha256) barra o segundo, que deve virar 200 sem deixar arquivo órfão."""

    first = env.upload().json()
    real = VideoRepo.get_by_sha256
    calls = {"n": 0}

    def racy(self: VideoRepo, sha256: str):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return None if calls["n"] == 1 else real(self, sha256)  # 1ª checagem "perde" a corrida

    monkeypatch.setattr(VideoRepo, "get_by_sha256", racy)
    again = env.upload()
    assert calls["n"] == 2  # passou pelo caminho do IntegrityError
    assert again.status_code == 200, again.text
    body = again.json()
    assert body["deduplicated"] is True and body["video_id"] == first["video_id"]
    assert body["job_id"] == first["job_id"] and len(env.queue.tasks) == 1
    assert [p.name for p in env.rt.settings.incoming_dir.glob("*")] == [f"{first['video_id']}.mp4"]
    assert len(env.client.get("/videos").json()) == 1


def test_renamed_text_file_is_rejected_as_unsupported_media(env: Env, tmp_path: Path) -> None:
    fake = tmp_path / "notas.mp4"
    fake.write_text("isto não é um vídeo", encoding="utf-8")
    res = env.upload(fake)
    assert res.status_code == 415
    assert res.json()["error"]["code"] == "UNSUPPORTED_MEDIA" and res.json()["error"]["hint"]
    assert list(env.rt.settings.incoming_dir.glob("*")) == []
    assert env.client.get("/videos").json() == []


def test_unsupported_extension_is_rejected(env: Env, tmp_path: Path) -> None:
    txt = tmp_path / "notas.txt"
    txt.write_text("oi", encoding="utf-8")
    res = env.upload(txt)
    assert res.status_code == 415 and res.json()["error"]["code"] == "UNSUPPORTED_MEDIA"


def test_upload_over_limit_is_413_and_leaves_nothing(
    settings: Settings, rt: Runtime, tmp_path: Path
) -> None:
    small = settings.model_copy(update={"max_upload_mb": 1})
    services = Services(small, queue=InlineQueue(), bus=rt.bus, store=rt.store)
    big = tmp_path / "grande.mp4"
    big.write_bytes(b"\0" * (2 << 20))
    with TestClient(create_app(small, services=services)) as client, big.open("rb") as fh:
        res = client.post("/videos/upload", files={"file": ("grande.mp4", fh, "video/mp4")})
    assert res.status_code == 413 and res.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert list(small.incoming_dir.glob("*")) == []


def test_oversized_upload_is_rejected_before_the_body_is_read(
    settings: Settings, rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressão: o multipart do Starlette grava o arquivo inteiro num temporário antes da rota;
    o 413 só vinha depois de o disco receber tudo. Com ``Content-Length`` acima do limite, a
    requisição nem chega à rota."""

    def must_not_run(*_a: object, **_k: object) -> None:
        raise AssertionError("o corpo não deveria ter sido lido")

    monkeypatch.setattr(videos, "store_stream", must_not_run)
    small = settings.model_copy(update={"max_upload_mb": 1})
    services = Services(small, queue=InlineQueue(), bus=rt.bus, store=rt.store)
    big = tmp_path / "grande.mp4"
    big.write_bytes(b"\0" * (3 << 20))
    with TestClient(create_app(small, services=services)) as client, big.open("rb") as fh:
        res = client.post("/videos/upload", files={"file": ("grande.mp4", fh, "video/mp4")})
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "FILE_TOO_LARGE" and res.json()["error"]["hint"]


def test_invalid_options_is_422(env: Env) -> None:
    assert env.upload(options="{nao-json").status_code == 422
    assert env.upload(options=json.dumps({"license": "pirata"})).status_code == 422
    assert env.upload(options=json.dumps({"extra": 1})).status_code == 422


def test_queue_failure_returns_503_and_rolls_back(settings: Settings, rt: Runtime) -> None:
    class BrokenQueue:
        def enqueue_index(self, task: IndexVideoTask) -> str:
            raise ConnectionError("redis fora")

    services = Services(settings, queue=BrokenQueue(), bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, services=services)) as client, VIDEO.open("rb") as fh:
        res = client.post("/videos/upload", files={"file": ("a.mp4", fh, "video/mp4")})
        assert res.status_code == 503 and res.json()["error"]["code"] == "STAGE_FAILED"
        assert client.get("/videos").json() == []
    assert list(settings.incoming_dir.glob("*")) == []


def test_unknown_ids_return_error_response(env: Env) -> None:
    for url, code in [
        ("/videos/vid_nope", "VIDEO_NOT_FOUND"),
        ("/videos/vid_nope/stream", "VIDEO_NOT_FOUND"),
        ("/videos/vid_nope/scenes", "VIDEO_NOT_FOUND"),
        ("/videos/vid_nope/transcript", "VIDEO_NOT_FOUND"),
        ("/jobs/job_nope", "JOB_NOT_FOUND"),
        ("/jobs/job_nope/events", "JOB_NOT_FOUND"),
        ("/frames/vid_nope_f000000000.jpg", "VIDEO_NOT_FOUND"),
    ]:
        res = env.client.get(url)
        assert res.status_code == 404 and res.json()["error"]["code"] == code, url
    assert env.client.delete("/videos/vid_nope").status_code == 404


def test_unexpected_errors_are_error_responses(settings: Settings, rt: Runtime) -> None:
    """Regressão: exceção não prevista (ex.: Chroma fora ao montar a busca) virava 500 em texto
    puro; o PRD 5.7 exige ``ErrorResponse`` em todo 4xx/5xx."""

    class BrokenServices(Services):
        @property
        def search(self):  # type: ignore[no-untyped-def,override]
            raise ConnectionError("chroma fora")

    services = BrokenServices(settings, queue=InlineQueue(), bus=rt.bus, store=rt.store)
    app = create_app(settings, services=services)
    with TestClient(app, raise_server_exceptions=False) as client:
        res = client.post("/search", json={"query": "vermelho"})
    assert res.status_code == 500
    err = res.json()["error"]
    assert err["code"] == "STAGE_FAILED" and "ConnectionError" in err["message"] and err["hint"]


def test_health_does_not_wait_for_a_hanging_dependency(
    settings: Settings, rt: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(health, "HEALTH_DEADLINE_S", 0.3)
    release = threading.Event()

    def hang(_: Settings) -> str:
        release.wait(5)
        return "ok"

    checks = {"sqlite": lambda _s: "ok", "redis": hang, "chroma": lambda _s: "ok"}
    services = Services(settings, queue=InlineQueue(), bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, checks, services)) as client:
        started = time.perf_counter()
        res = client.get("/health")
        elapsed = time.perf_counter() - started
    release.set()
    assert res.status_code == 503 and elapsed < 2.0
    assert res.json()["deps"] == {"sqlite": "ok", "redis": "error", "chroma": "ok"}
    assert res.json()["status"] == "degraded"
