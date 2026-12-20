"""Cancelamento de jobs (RF-27): fila, execução cooperativa e corridas com o worker."""

from __future__ import annotations

import shutil
from typing import Any

import pytest

from ctrlf.db.repo import JobRepo, MediaRepo
from ctrlf.db.repo_job_control import JobControl
from ctrlf.pipeline import cancel as cancel_mod
from ctrlf.pipeline import stages
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.progress import InMemoryBus
from ctrlf.schemas.jobs import JobStatus, Stage
from tests.integration.retry_env import JobsEnv, jobs_env_fixture  # noqa: F401 - fixture

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def _assert_clean(env: JobsEnv, video_id: str) -> None:
    store = env.rt.store
    for name in (store.visual_name, store.scenes_name, store.speech_name):
        assert store.count(name, video_id) == 0
    conn = env.db()
    try:
        media = MediaRepo(conn)
        assert media.frames(video_id) == [] and media.scenes(video_id) == []
        assert media.transcript(video_id) == [] and media.speech_windows(video_id) == []
    finally:
        conn.close()
    assert not (env.settings.thumbs_dir / video_id).exists()


def test_cancel_queued_job_removes_it_from_queue(jobs_env: JobsEnv) -> None:
    env = jobs_env
    ingest = env.upload()
    res = env.client.post(f"/jobs/{ingest['job_id']}:cancel")
    assert res.status_code == 202, res.text
    body = res.json()
    assert body["status"] == "cancelled" and body["finished_at"] is not None
    assert env.queue.tasks == [] and env.queue.run_pending() == 0
    assert env.video(ingest["video_id"])["status"] == "failed"
    assert env.published(ingest["job_id"], "done") == [
        {"job_id": ingest["job_id"], "status": "cancelled", "progress": 0.0}
    ]
    # o vídeo continua disponível para DELETE; o arquivo original não é apagado
    assert any(env.settings.incoming_dir.glob(f"{ingest['video_id']}.*"))
    # job cancelado não pode ser retentado (PRD: 409 se não estiver failed)
    assert env.client.post(f"/jobs/{ingest['job_id']}:retry").status_code == 409


def test_cancel_running_job_stops_between_stages_and_cleans_up(
    jobs_env: JobsEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = jobs_env
    ingest = env.upload()
    job_id = ingest["job_id"]
    bus = env.rt.bus
    assert isinstance(bus, InMemoryBus)
    original = bus.publish
    answers: list[Any] = []

    def publish(jid: str, event: str, data: dict[str, Any]) -> None:
        original(jid, event, data)
        # Cancela quando o estágio frames termina (as miniaturas já existem no disco).
        if event == "progress" and data["message"] == "frames completed" and not answers:
            answers.append(env.client.post(f"/jobs/{job_id}:cancel"))

    monkeypatch.setattr(bus, "publish", publish)
    env.queue.run_pending()
    assert answers and answers[0].status_code == 202
    assert answers[0].json()["status"] == "cancelled"
    assert env.statuses == ["cancelled"]
    job = env.job(job_id)
    assert job["status"] == "cancelled"
    assert Stage.VISUAL_EMBED.value not in job["stages_done"]  # parou antes do próximo estágio
    assert env.video(ingest["video_id"])["status"] == "failed"
    done = env.published(job_id, "done")
    assert len(done) == 1 and done[0]["status"] == "cancelled"
    _assert_clean(env, ingest["video_id"])


def test_cancel_inside_long_stage_loop_via_progress(
    jobs_env: JobsEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checagem também roda em ``ctx.progress`` (laços longos), não só entre estágios."""

    monkeypatch.setattr(cancel_mod, "CHECK_INTERVAL_S", 0.0)  # sem throttle: checa a cada frame
    env = jobs_env
    ingest = env.upload()
    job_id = ingest["job_id"]
    original = stages.save_thumbnail
    seen: list[int] = []

    def save_then_cancel(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        seen.append(1)
        if len(seen) == 1:  # cancela depois da 1ª miniatura; o ctx.progress seguinte percebe
            conn = env.db()
            try:
                assert JobControl(conn).cancel(job_id, JobStatus.RUNNING)
            finally:
                conn.close()
        return out

    monkeypatch.setattr(stages, "save_thumbnail", save_then_cancel)
    env.queue.run_pending()
    assert len(seen) == 1 and env.statuses == ["cancelled"]  # nenhum frame a mais
    job = env.job(job_id)
    assert Stage.FRAMES.value not in job["stages_done"]  # interrompido dentro do laço
    _assert_clean(env, ingest["video_id"])


def test_cancel_race_job_cancelled_before_worker_claims(jobs_env: JobsEnv, rt: Runtime) -> None:
    """A fila não conseguiu remover a task (ex.: Redis caiu): o executor recusa o job."""
    env = jobs_env
    ingest = env.upload()
    task = env.queue.tasks[0]
    conn = env.db()
    try:
        assert JobControl(conn).cancel(ingest["job_id"], JobStatus.QUEUED)
        assert execute(rt, task, conn) is JobStatus.CANCELLED
        row = JobRepo(conn).get_row(ingest["job_id"])
        assert row["status"] == "cancelled" and row["attempts"] == 0 and row["stages_done"] == "[]"
    finally:
        conn.close()


def test_cancel_terminal_job_is_a_noop(jobs_env: JobsEnv) -> None:
    env = jobs_env
    ingest = env.upload()
    env.queue.run_pending()
    res = env.client.post(f"/jobs/{ingest['job_id']}:cancel")
    assert res.status_code == 202 and res.json()["status"] == "succeeded"
    assert env.video(ingest["video_id"])["status"] == "ready"
    assert env.client.post("/jobs/job_000000000000:cancel").status_code == 404


def test_success_after_cancel_is_not_overwritten(jobs_env: JobsEnv, rt: Runtime) -> None:
    """Cancelamento durante o último estágio: o executor não grava succeeded por cima."""
    env = jobs_env
    env.upload()
    task = env.queue.tasks[0]
    conn = env.db()
    try:
        control = JobControl(conn)
        assert control.claim(task.job_id)
        assert control.cancel(task.job_id, JobStatus.RUNNING)
        assert not control.finish_running(task.job_id, JobStatus.SUCCEEDED)
        assert control.status(task.job_id) is JobStatus.CANCELLED
    finally:
        conn.close()
