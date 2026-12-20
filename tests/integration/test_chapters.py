"""Capítulos ponta a ponta (RF-20/RF-21): estágio, job ``chapters`` e endpoints."""

from __future__ import annotations

import itertools
import json
import re
import shutil
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, MediaRepo, SceneRow, VideoRepo
from ctrlf.db.repo_chapters import ChapterRepo
from ctrlf.db.sqlite import connect
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stage_chapters import execute_chapters, generate_chapters, make_chain
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.primitives import new_job_id, new_video_id, scene_id
from ctrlf.schemas.tasks import ChaptersTask, IndexVideoTask
from ctrlf.schemas.videos import VideoSource, VideoStatus
from tests.integration.conftest import enqueue

ffprobe = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


@dataclass
class StubResult:
    data: dict[str, Any]
    provider: str
    warnings: list[str] = field(default_factory=list)


class StubChain:
    """Cadeia VLM de teste com a interface de ``ctrlf.vlm.get_vlm_chain()``."""

    def __init__(self, provider: str = "ollama") -> None:
        self.provider = provider
        self.calls: list[bool] = []

    def run(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        *,
        cloud_allowed: bool = False,
        timeout_s: float = 60.0,
    ) -> StubResult:
        self.calls.append(cloud_allowed)

        data = json.loads(re.search(r"<dados>\n(.*)\n</dados>", prompt, re.S).group(1))  # type: ignore[union-attr]
        chapters = [
            {"idx": c["idx"], "title": f"Parte {c['idx'] + 1}", "summary": "resumo"} for c in data
        ]
        return StubResult({"chapters": chapters}, self.provider)


def _long_video(rt: Runtime, db: sqlite3.Connection, *, cloud: bool = False) -> str:
    """Vídeo sintético de 600 s: 10 cenas de 60 s; as 5 primeiras "vermelhas", as 5 últimas
    "azuis"; fala sobre receitas até 300 s e sobre futebol depois; um track de ``cup``."""
    vid = new_video_id()
    videos = VideoRepo(db)
    videos.create(vid, source=VideoSource.UPLOAD, title="longo", cloud_vlm_allowed=cloud)
    videos.update_probe(vid, duration_s=600.0, fps=30, width=640, height=360, has_audio=True)
    videos.set_status(vid, VideoStatus.READY)
    media = MediaRepo(db)
    media.replace_scenes(vid, [SceneRow(i, i * 60.0, (i + 1) * 60.0) for i in range(10)])
    red, blue = np.zeros(768, np.float32), np.zeros(768, np.float32)
    red[0], blue[2] = 1.0, 1.0
    rt.store.upsert_scenes(
        [scene_id(vid, i) for i in range(10)],
        np.stack([red if i < 5 else blue for i in range(10)]),
        [
            {
                "video_id": vid,
                "scene_idx": i,
                "t_start": i * 60.0,
                "t_end": (i + 1) * 60.0,
                "t_best": i * 60.0 + 30,
                "keyframe_id": "",
            }
            for i in range(10)
        ],
    )
    segs = [
        {"t_start": t, "t_end": t + 8.0, "text": "receita de bolo com farinha e ovos."}
        for t in range(0, 290, 10)
    ] + [
        {"t_start": t, "t_end": t + 8.0, "text": "futebol gol do time no campeonato."}
        for t in range(310, 600, 10)
    ]
    media.replace_transcript(vid, segs, "asr")
    db.execute(
        "INSERT INTO tracks(video_id, track_id, cls, t_start, t_end, n_obs, best_conf,"
        " best_frame_t) VALUES (?,?,?,?,?,?,?,?)",
        (vid, 1, "cup", 0.0, 100.0, 50, 0.9, 10.0),
    )
    db.commit()
    return vid


def test_generate_chapters_on_long_video_with_llm(rt: Runtime, db: sqlite3.Connection) -> None:
    vid = _long_video(rt, db)
    chain = StubChain()
    result = generate_chapters(
        db, rt.store, rt.models, rt.settings, vid, ["ollama", "none"],
        chain_factory=lambda _s, _p: chain,
    )  # fmt: skip
    chapters = ChapterRepo(db).list(vid)
    assert len(chain.calls) == 1 and chain.calls == [False]  # 1 chamada; sem opt-in de nuvem
    assert result.source == "llm:ollama" and {c.source for c in chapters} == {"llm:ollama"}
    # A2.2: 2 ≤ n ≤ 15, intervalos válidos e contíguos; N = round(600/120) = 5
    assert 2 <= len(chapters) <= 15 and len(chapters) == 5
    assert all(c.t_end > c.t_start for c in chapters)
    assert all(a.t_end <= b.t_start + 0.01 for a, b in itertools.pairwise(chapters))
    assert chapters[0].t_start == 0.0 and chapters[-1].t_end == 600.0
    assert 300.0 in [c.t_start for c in chapters]  # mudança de cena + assunto: maior s_i
    assert [c.title for c in chapters] == [f"Parte {i + 1}" for i in range(5)]


def test_generate_chapters_heuristic_and_cloud_flag(rt: Runtime, db: sqlite3.Connection) -> None:
    vid = _long_video(rt, db, cloud=True)
    chain = StubChain(provider="gemini")
    generate_chapters(
        db, rt.store, rt.models, rt.settings, vid, ["gemini", "none"],
        chain_factory=lambda _s, _p: chain,
    )  # fmt: skip
    assert chain.calls == [True]  # opt-in do vídeo + gemini na cadeia ⇒ cloud_allowed
    generate_chapters(db, rt.store, rt.models, rt.settings, vid, ["none"])  # sem LLM
    chapters = ChapterRepo(db).list(vid)
    assert {c.source for c in chapters} == {"heuristic"}
    assert "receita" in chapters[0].title.lower() or "bolo" in chapters[0].title.lower()
    assert "futebol" in " ".join(chapters[-1].keywords)
    assert ChapterRepo(db).top_classes(vid, 0, 120) == ["cup"]


def test_make_chain_respects_provider_chain(settings: Settings) -> None:
    assert make_chain(settings, ["none"]) is None
    chain = make_chain(settings, ["ollama", "none"])  # modo fake: FakeVLM devolve {} ⇒ fallback
    assert chain is not None and chain.order == ["ollama", "none"]  # type: ignore[attr-defined]


@ffprobe
def test_pipeline_chapters_stage_on_fixture(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db)
    task.options.chapters = True
    assert execute(rt, task, db) is JobStatus.SUCCEEDED
    assert Stage.CHAPTERS in JobRepo(db).stages_done(task.job_id)
    chapters = ChapterRepo(db).list(vid)
    # 12 s < 2 x 45 s ⇒ um único capítulo; FakeVLM devolve {} ⇒ 2 tentativas ⇒ heurístico
    assert [(c.t_start, c.t_end, c.source) for c in chapters] == [(0.0, 12.0, "heuristic")]
    assert chapters[0].title.lower() == ", ".join(chapters[0].keywords[:3])  # top-3 TF-IDF
    assert chapters[0].summary.startswith("Hoje vamos falar sobre gradiente descendente.")


# ------------------------------------------------------------------ API
class Env:
    def __init__(self, client: TestClient, queue: InlineQueue) -> None:
        self.client, self.queue = client, queue


@pytest.fixture
def env(settings: Settings, rt: Runtime) -> Iterator[Env]:
    def run_index(task: IndexVideoTask) -> None:
        conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
        try:
            execute(rt, task, conn)
        finally:
            conn.close()

    def run_chapters(task: ChaptersTask) -> None:
        conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
        try:
            execute_chapters(rt, task, conn, chain_factory=lambda _s, _p: StubChain())
        finally:
            conn.close()

    queue = InlineQueue(run_index, run_chapters)
    services = Services(settings, queue=queue, bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, services=services)) as client:
        yield Env(client, queue)


def test_get_chapters_404_and_409(env: Env, rt: Runtime, db: sqlite3.Connection) -> None:
    res = env.client.get("/videos/vid_000000000000/chapters")
    assert res.status_code == 404 and res.json()["error"]["code"] == "VIDEO_NOT_FOUND"
    vid = new_video_id()
    VideoRepo(db).create(vid, source=VideoSource.UPLOAD)  # pending
    res = env.client.get(f"/videos/{vid}/chapters")
    assert res.status_code == 409 and res.json()["error"]["code"] == "VIDEO_NOT_READY"
    res = env.client.post(f"/videos/{vid}/chapters:regenerate")
    assert res.status_code == 409


def test_regenerate_chapters_creates_job_and_runs(
    env: Env, rt: Runtime, db: sqlite3.Connection
) -> None:
    vid = _long_video(rt, db)
    assert env.client.get(f"/videos/{vid}/chapters").json() == {"video_id": vid, "chapters": []}
    res = env.client.post(
        f"/videos/{vid}/chapters:regenerate", json={"provider_chain": ["ollama", "none"]}
    )
    assert res.status_code == 202, res.text
    job_id = res.json()["job_id"]
    assert set(res.json()) == {"job_id"} and job_id.startswith("job_")
    job = env.client.get(f"/jobs/{job_id}").json()
    assert job["kind"] == "chapters" and job["status"] == "queued"
    task = ChaptersTask.model_validate_json(JobRepo(db).payload(job_id))
    assert task.provider_chain == ["ollama", "none"] and task.video_id == vid

    assert env.queue.run_pending() == 1
    job = env.client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "succeeded" and job["stages_done"] == ["chapters"]
    assert job["progress"] == 1.0
    body = env.client.get(f"/videos/{vid}/chapters").json()
    assert len(body["chapters"]) == 5 and {c["source"] for c in body["chapters"]} == {"llm:ollama"}
    assert VideoRepo(db).get(vid)["status"] == "ready"  # regenerar não mexe no status


def test_regenerate_defaults_and_validation(env: Env, rt: Runtime, db: sqlite3.Connection) -> None:
    vid = _long_video(rt, db)
    res = env.client.post(f"/videos/{vid}/chapters:regenerate")  # sem corpo: VLM_PROVIDER_CHAIN
    assert res.status_code == 202
    task = ChaptersTask.model_validate_json(JobRepo(db).payload(res.json()["job_id"]))
    assert task.provider_chain == ["ollama", "none"]
    bad = env.client.post(f"/videos/{vid}/chapters:regenerate", json={"provider_chain": ["gpt"]})
    assert bad.status_code == 422
    # a rota com ":" não pode ser engolida por outra
    assert env.client.get(f"/videos/{vid}/chapters:regenerate").status_code in (404, 405)


def test_chapters_job_failure_is_recorded(rt: Runtime, db: sqlite3.Connection) -> None:
    vid = _long_video(rt, db)
    task = ChaptersTask(job_id=new_job_id(), video_id=vid, provider_chain=["none"])
    JobRepo(db).create(task.job_id, vid, "chapters", task.model_dump_json())

    def boom(_s: Settings, _p: Sequence[str]) -> None:
        raise RuntimeError("cadeia quebrada")

    assert execute_chapters(rt, task, db, chain_factory=boom) is JobStatus.FAILED
    job = JobRepo(db).get(task.job_id)
    assert job is not None and job.error is not None and job.error.stage is Stage.CHAPTERS
    assert rt.bus.published[-1][1] == "done"  # type: ignore[union-attr]


def test_chapters_job_cancelled_in_queue_is_not_resurrected(
    env: Env, rt: Runtime, db: sqlite3.Connection
) -> None:
    """Regressão: ``execute_chapters`` usava ``JobRepo.start``/``finish`` incondicionais. Um job
    cancelado na fila que o worker já tinha retirado do RQ voltava a ``running`` e terminava
    ``succeeded``, sobrescrevendo o cancelamento (e regravando os capítulos)."""
    vid = _long_video(rt, db)
    res = env.client.post(f"/videos/{vid}/chapters:regenerate", json={"provider_chain": ["none"]})
    job_id = res.json()["job_id"]
    task = ChaptersTask.model_validate_json(JobRepo(db).payload(job_id))
    env.queue.chapter_tasks.clear()  # o worker já tinha retirado a task do RQ
    cancelled = env.client.post(f"/jobs/{job_id}:cancel")
    assert cancelled.status_code == 202 and cancelled.json()["status"] == "cancelled"

    chain = StubChain()
    status = execute_chapters(rt, task, db, chain_factory=lambda _s, _p: chain)
    assert status is JobStatus.CANCELLED and chain.calls == []
    job = env.client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "cancelled" and job["stages_done"] == []
    assert ChapterRepo(db).list(vid) == []  # nada foi gerado
    assert rt.bus.published[-1][1:] == (  # type: ignore[union-attr]
        "done",
        {"job_id": job_id, "status": "cancelled", "progress": 0.0},
    )
