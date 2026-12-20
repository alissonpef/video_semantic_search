"""Fixtures de integração: runtime com fakes + Chroma em disco temporário + helper de enfileirar."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import chromadb
import pytest

from ctrlf.config import Settings
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.embed import get_image_embedder, get_speech_embedder
from ctrlf.index.chroma_store import ChromaStore, close_client
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.queue.progress import InMemoryBus
from ctrlf.schemas.primitives import new_job_id, new_video_id
from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask
from ctrlf.schemas.videos import VideoSource
from tests.conftest import FIXTURES

VIDEO = FIXTURES / "sample_3scenes.mp4"


@pytest.fixture
def rt(settings: Settings, tmp_path: Path) -> Iterator[Runtime]:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    store = ChromaStore(
        client, get_image_embedder(settings).slug, get_speech_embedder(settings).slug
    )
    try:
        yield Runtime(settings, store, Models(settings), bus=InMemoryBus(), sleep=lambda _s: None)
    finally:
        close_client(client)


def enqueue(
    settings: Settings, conn: sqlite3.Connection, **opts: object
) -> tuple[IndexVideoTask, str]:
    """Replica a rota de upload: arquivo em incoming/, linha em videos, job queued."""
    video_id, job_id = new_video_id(), new_job_id()
    settings.incoming_dir.mkdir(parents=True, exist_ok=True)
    incoming = settings.incoming_dir / f"{video_id}.mp4"
    shutil.copy2(VIDEO, incoming)
    VideoRepo(conn).create(video_id, source=VideoSource.UPLOAD, sha256=video_id.ljust(64, "0"))
    options = IndexOptions(
        profile="cpu",
        visual_fps=float(opts.get("visual_fps", 0.5)),  # type: ignore[arg-type]
        asr_engine=opts.get("asr_engine", "faster_whisper"),  # type: ignore[arg-type]
        use_youtube_captions=False,
        detect_track=False,
        chapters=False,
    )
    task = IndexVideoTask(
        job_id=job_id,
        video_id=video_id,
        source=VideoSource.UPLOAD,
        source_ref=str(incoming),
        options=options,
        resume=bool(opts.get("resume", False)),
    )
    JobRepo(conn).create(job_id, video_id, "index_video", task.model_dump_json())
    return task, video_id
