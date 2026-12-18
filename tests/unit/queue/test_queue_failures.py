"""Jobs que o RQ abandona (timeout, OOM, worker morto) não podem ficar ``running`` no SQLite."""

from __future__ import annotations

import importlib
import sqlite3
from typing import Any

import pytest

from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.queue import tasks, worker_main
from ctrlf.queue.client import RqQueue
from ctrlf.queue.progress import InMemoryBus
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask
from ctrlf.schemas.videos import VideoSource, VideoStatus


def _task() -> IndexVideoTask:
    return IndexVideoTask(
        job_id="job_000000000001",
        video_id="vid_000000000001",
        source=VideoSource.UPLOAD,
        source_ref="/data/incoming/vid_000000000001.mp4",
        options=IndexOptions(
            profile="cpu",
            visual_fps=0.5,
            asr_engine="none",
            use_youtube_captions=False,
            detect_track=False,
            chapters=False,
        ),
    )


@pytest.fixture
def running(db: sqlite3.Connection) -> IndexVideoTask:
    task = _task()
    VideoRepo(db).create(task.video_id, source=VideoSource.UPLOAD)
    jobs = JobRepo(db)
    jobs.create(task.job_id, task.video_id, "index_video", task.model_dump_json())
    jobs.start(task.job_id)
    jobs.set_progress(
        task.job_id, stage=Stage.VISUAL_EMBED, stage_progress=0.5, progress=0.4, message="x"
    )
    return task


def test_mark_interrupted_fails_a_running_job_once(
    settings: Settings, db: sqlite3.Connection, running: IndexVideoTask
) -> None:
    bus = InMemoryBus()
    payload = running.model_dump_json()
    assert tasks.mark_interrupted(settings.sqlite_path, payload, "JobTimeoutException", bus)  # type: ignore[arg-type]
    job = JobRepo(db).get(running.job_id)
    assert job is not None and job.status is JobStatus.FAILED and job.finished_at is not None
    assert job.error is not None and job.error.code.value == "STAGE_FAILED"
    assert job.error.stage is Stage.VISUAL_EMBED and "JobTimeoutException" in job.error.message
    assert VideoRepo(db).get(running.video_id)["status"] == "failed"
    assert bus.published == [
        (running.job_id, "done", {"job_id": running.job_id, "status": "failed", "progress": 0.4})
    ]
    # idempotente: um segundo aviso (callback + handler) não reescreve nem republica
    assert not tasks.mark_interrupted(settings.sqlite_path, payload, "outro", bus)  # type: ignore[arg-type]
    assert len(bus.published) == 1


def test_mark_interrupted_never_overrides_a_terminal_job(
    settings: Settings, db: sqlite3.Connection, running: IndexVideoTask
) -> None:
    JobRepo(db).finish(running.job_id, JobStatus.SUCCEEDED)
    VideoRepo(db).set_status(running.video_id, VideoStatus.READY)
    assert not tasks.mark_interrupted(settings.sqlite_path, running.model_dump_json(), "x")  # type: ignore[arg-type]
    assert JobRepo(db).get(running.job_id).status is JobStatus.SUCCEEDED  # type: ignore[union-attr]
    assert VideoRepo(db).get(running.video_id)["status"] == "ready"


def test_rq_callbacks_resolve_the_payload_from_the_rq_job(
    settings: Settings,
    db: sqlite3.Connection,
    running: IndexVideoTask,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = InMemoryBus()
    monkeypatch.setattr(tasks, "get_settings", lambda: settings)
    monkeypatch.setattr(tasks, "RedisBus", lambda _client: bus)

    class RqJob:
        args = (running.model_dump_json(),)

    tasks.on_work_horse_killed(RqJob(), 123, 9, None)
    assert JobRepo(db).get(running.job_id).status is JobStatus.FAILED  # type: ignore[union-attr]
    assert bus.published[-1][1] == "done"
    tasks.on_index_failure(RqJob(), None, TimeoutError, TimeoutError("2h"), None)  # já terminal
    assert len(bus.published) == 1


def test_enqueue_registers_the_failure_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeQueue:
        def enqueue(self, *args: Any, **kwargs: Any) -> Any:
            captured.update(kwargs, args=args)
            return type("J", (), {"id": kwargs["job_id"]})()

    monkeypatch.setattr(RqQueue, "_queue", lambda self, name: FakeQueue())
    task = _task()
    RqQueue("redis://unused").enqueue_index(task)
    callback = captured["on_failure"]
    module, _, name = callback.name.rpartition(".")
    assert getattr(importlib.import_module(module), name) is tasks.on_index_failure
    assert captured["args"] == ("ctrlf.queue.tasks.run_index_video", task.model_dump_json())
    assert captured["job_timeout"] == "2h" and captured["job_id"].startswith(task.job_id)


def test_worker_installs_the_work_horse_killed_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeWorker:
        def __init__(self, queues: Any, **kwargs: Any) -> None:
            captured.update(kwargs, queues=[q.name for q in queues])

        def work(self, **kwargs: Any) -> None:
            captured["work"] = kwargs

    monkeypatch.setattr(worker_main, "Worker", FakeWorker)
    worker_main.main()
    assert captured["work_horse_killed_handler"] is tasks.on_work_horse_killed
    assert captured["queues"] == ["index", "chapters"] and captured["work"] == {
        "with_scheduler": True
    }
