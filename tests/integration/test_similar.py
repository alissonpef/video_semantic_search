"""Cenas semelhantes (RF-22, critério A2.3)."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from tests.integration.conftest import enqueue

ffprobe = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


@pytest.fixture
def client(settings: Settings, rt: Runtime) -> Iterator[TestClient]:
    services = Services(settings, queue=InlineQueue(), bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, services=services)) as c:
        yield c


@pytest.fixture
def two_videos(rt: Runtime, db: sqlite3.Connection) -> tuple[str, str]:
    """A fixture indexada duas vezes: as cenas dos dois vídeos são idênticas (empate exato)."""
    ids = []
    for _ in range(2):
        task, vid = enqueue(rt.settings, db)
        execute(rt, task, db)
        ids.append(vid)
    return ids[0], ids[1]


@ffprobe
def test_similar_query_scene_comes_first(client: TestClient, two_videos: tuple[str, str]) -> None:
    """A2.3: sem excluir o próprio vídeo, a cena consultada aparece em 1º."""
    a, b = two_videos
    for vid, t in ((a, 2.0), (b, 2.0), (a, 6.0), (b, 10.5)):
        res = client.post("/similar", json={"video_id": vid, "t": t, "top_k": 5})
        assert res.status_code == 200, res.text
        d = res.json()
        assert d["hits"][0]["video_id"] == d["query_scene"]["video_id"] == vid
        assert d["hits"][0]["scene_idx"] == d["query_scene"]["scene_idx"]
        assert d["query_scene"]["t_start"] <= t <= d["query_scene"]["t_end"]
    d = client.post("/similar", json={"video_id": a, "t": 2.0, "top_k": 5}).json()
    assert d["query_scene"]["scene_idx"] == 0 and d["hits"][0]["similarity"] == pytest.approx(1.0)
    # a cena idêntica (vermelha) do outro vídeo vem logo depois
    assert (d["hits"][1]["video_id"], d["hits"][1]["scene_idx"]) == (b, 0)
    assert len(d["hits"]) == 5 and d["hits"][0]["thumbnail_url"].startswith("/frames/")
    assert client.get(d["hits"][0]["thumbnail_url"]).status_code == 200
    sims = [h["similarity"] for h in d["hits"][1:]]
    assert sims == sorted(sims, reverse=True)


@ffprobe
def test_similar_can_exclude_same_video(client: TestClient, two_videos: tuple[str, str]) -> None:
    a, b = two_videos
    res = client.post(
        "/similar", json={"video_id": a, "t": 5.0, "top_k": 10, "exclude_same_video": True}
    )
    d = res.json()
    assert res.status_code == 200 and d["hits"]
    assert all(h["video_id"] == b for h in d["hits"])
    assert d["hits"][0]["scene_idx"] == d["query_scene"]["scene_idx"] == 1  # azul ↔ azul


@ffprobe
def test_similar_ignores_orphan_embeddings_of_deleted_videos(
    client: TestClient, two_videos: tuple[str, str], db: sqlite3.Connection
) -> None:
    a, b = two_videos
    db.execute("DELETE FROM videos WHERE id=?", (b,))  # some do SQL; o Chroma continua com as cenas
    db.commit()
    d = client.post("/similar", json={"video_id": a, "t": 2.0, "top_k": 20}).json()
    assert {h["video_id"] for h in d["hits"]} == {a}


@ffprobe
def test_similar_404s(client: TestClient, two_videos: tuple[str, str]) -> None:
    a, _ = two_videos
    res = client.post("/similar", json={"video_id": "vid_000000000000", "t": 1.0})
    assert res.status_code == 404 and res.json()["error"]["code"] == "VIDEO_NOT_FOUND"
    res = client.post("/similar", json={"video_id": a, "t": 99.0})  # além da duração
    assert res.status_code == 404
    assert client.post("/similar", json={"video_id": a, "t": -1}).status_code == 422
    assert client.post("/similar", json={"video_id": a, "t": 12.0}).status_code == 200  # fim
