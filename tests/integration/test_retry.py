"""Retry de jobs (RF-26, critério A2.8): retoma do estágio que falhou, sem refazer os anteriores.

    CTRLF_FAKE_MODELS=1 CTRLF_FAIL_AT_STAGE=visual_embed \\
        uv run pytest tests/integration/test_retry.py -q

O ``conftest`` limpa as variáveis ``CTRLF_*`` antes de cada teste, então o estágio de falha é lido
na importação do módulo (padrão ``visual_embed``) e injetado só na primeira execução do job.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Any

import pytest

from ctrlf.db.repo import JobRepo
from ctrlf.queue.tasks import mark_interrupted
from ctrlf.schemas.jobs import Stage
from ctrlf.schemas.tasks import IndexVideoTask
from tests.integration.conftest import VIDEO
from tests.integration.retry_env import JobsEnv, jobs_env_fixture  # noqa: F401 - fixture

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")

FAIL_AT = os.environ.get("CTRLF_FAIL_AT_STAGE") or Stage.VISUAL_EMBED.value
ORDER = [s.value for s in Stage]


def _stage_seconds(env: JobsEnv, job_id: str) -> dict[str, float]:
    conn = env.db()
    try:
        row = JobRepo(conn).get_row(job_id)
        assert row is not None
        return dict(json.loads(row["metrics_json"] or "{}").get("stage_seconds", {}))
    finally:
        conn.close()


def _row(env: JobsEnv, job_id: str) -> Any:
    conn = env.db()
    try:
        return JobRepo(conn).get_row(job_id)
    finally:
        conn.close()


def _fail_once(env: JobsEnv) -> dict[str, Any]:
    ingest = env.upload()
    env.fail_at = FAIL_AT
    env.queue.run_pending()
    job = env.job(ingest["job_id"])
    assert job["status"] == "failed" and job["error"]["stage"] == FAIL_AT
    assert env.video(ingest["video_id"])["status"] == "failed"
    return ingest


def test_retry_resumes_from_failed_stage(jobs_env: JobsEnv) -> None:
    """A2.8: após o retry, stages_done preserva os estágios anteriores e o job termina succeeded."""
    env = jobs_env
    ingest = _fail_once(env)
    job_id = ingest["job_id"]
    before = env.job(job_id)
    expected_done = ORDER[: ORDER.index(FAIL_AT)]
    assert before["stages_done"] == expected_done
    seconds_before = _stage_seconds(env, job_id)
    rq_before = _row(env, job_id)["rq_job_id"]

    res = env.client.post(f"/jobs/{job_id}:retry")
    assert res.status_code == 202, res.text
    queued = res.json()
    assert queued["job_id"] == job_id and queued["status"] == "queued" and queued["error"] is None
    assert queued["stages_done"] == expected_done
    assert env.video(ingest["video_id"])["status"] == "indexing"
    row = _row(env, job_id)
    assert row["rq_job_id"] != rq_before  # novo id no RQ, mesmo job
    assert IndexVideoTask.model_validate_json(row["payload_json"]).resume is True
    assert len(env.queue.tasks) == 1 and env.queue.tasks[0].resume is True

    assert env.queue.run_pending() == 1
    done = env.job(job_id)
    assert done["status"] == "succeeded" and done["progress"] == 1.0
    assert done["stages_done"][: len(expected_done)] == expected_done
    assert FAIL_AT in done["stages_done"] and Stage.FINALIZE.value in done["stages_done"]
    seconds_after = _stage_seconds(env, job_id)
    for stage in expected_done:  # não foram reexecutados
        assert seconds_after[stage] == seconds_before[stage]
    assert _row(env, job_id)["attempts"] == 2
    assert env.video(ingest["video_id"])["status"] == "ready"
    assert env.published(job_id, "done")[-1]["status"] == "succeeded"


def test_retry_requires_failed_status(jobs_env: JobsEnv) -> None:
    env = jobs_env
    ingest = env.upload()
    queued = env.client.post(f"/jobs/{ingest['job_id']}:retry")
    assert queued.status_code == 409 and queued.json()["error"]["code"] == "STAGE_FAILED"
    env.queue.run_pending()
    succeeded = env.client.post(f"/jobs/{ingest['job_id']}:retry")
    assert succeeded.status_code == 409
    assert env.client.post("/jobs/job_000000000000:retry").status_code == 404
    assert env.queue.tasks == []


def test_retry_twice_enqueues_once(jobs_env: JobsEnv) -> None:
    env = jobs_env
    ingest = _fail_once(env)
    assert env.client.post(f"/jobs/{ingest['job_id']}:retry").status_code == 202
    assert env.client.post(f"/jobs/{ingest['job_id']}:retry").status_code == 409
    assert len(env.queue.tasks) == 1


def test_retry_with_queue_down_returns_503_and_keeps_failed(
    jobs_env: JobsEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = jobs_env
    ingest = _fail_once(env)

    def broken(task: IndexVideoTask) -> str:
        raise ConnectionError("redis fora")

    monkeypatch.setattr(env.queue, "enqueue_index", broken)
    res = env.client.post(f"/jobs/{ingest['job_id']}:retry")
    assert res.status_code == 503
    job = env.job(ingest["job_id"])
    assert job["status"] == "failed" and job["error"]["stage"] == FAIL_AT
    row = _row(env, ingest["job_id"])
    assert IndexVideoTask.model_validate_json(row["payload_json"]).resume is False


def test_dedup_of_failed_video_points_to_last_job_for_retry(jobs_env: JobsEnv) -> None:
    env = jobs_env
    ingest = _fail_once(env)
    res = env.client.post(
        "/videos/upload", files={"file": ("again.mp4", _fixture_bytes(), "video/mp4")}
    )
    body = res.json()
    assert res.status_code == 200 and body["deduplicated"] is True
    assert body["job_id"] is None and body["video_id"] == ingest["video_id"]
    assert body["status_url"] == f"/jobs/{ingest['job_id']}"
    assert res.headers["link"] == f'</jobs/{ingest["job_id"]}:retry>; rel="retry"'
    # seguir a dica funciona
    assert env.client.post(f"{body['status_url']}:retry").status_code == 202


def test_retry_after_worker_killed_resumes(jobs_env: JobsEnv) -> None:
    """Processo morto: on_failure/work_horse_killed marcam failed; o retry retoma."""
    env = jobs_env
    ingest = _fail_once(env)  # estágios anteriores já gravados
    conn = env.db()
    try:  # simula o worker morto no meio da retentativa: job running sem desfecho
        conn.execute("UPDATE jobs SET status='running' WHERE id=?", (ingest["job_id"],))
        conn.commit()
        payload = JobRepo(conn).payload(ingest["job_id"])
    finally:
        conn.close()
    assert mark_interrupted(env.settings.sqlite_path, payload, "SIGKILL")  # type: ignore[arg-type]
    assert env.job(ingest["job_id"])["status"] == "failed"
    assert env.client.post(f"/jobs/{ingest['job_id']}:retry").status_code == 202
    env.queue.run_pending()
    assert env.job(ingest["job_id"])["status"] == "succeeded"


def _fixture_bytes() -> bytes:
    return VIDEO.read_bytes()
