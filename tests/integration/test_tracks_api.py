"""``GET /videos/{id}/tracks`` (PRD 5.7)."""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.db.repo_tracks import TrackRepo, TrackRow
from ctrlf.queue.client import InlineQueue
from ctrlf.schemas.videos import VideoSource

TRACKS = [
    TrackRow(3, "car", 1.0, 4.0, 7, 0.91, 2.5),
    TrackRow(4, "person", 0.0, 9.0, 18, 0.88, 3.0),
    TrackRow(5, "car", 6.0, 8.0, 5, 0.75, 7.0),
]


def client_with_tracks(settings: Settings, db: sqlite3.Connection) -> TestClient:
    VideoRepo(db).create("vid_a", source=VideoSource.UPLOAD, sha256="a" * 64)
    VideoRepo(db).create("vid_b", source=VideoSource.UPLOAD, sha256="b" * 64)
    TrackRepo(db).replace("vid_a", TRACKS)
    return TestClient(create_app(settings, services=Services(settings, queue=InlineQueue())))


def test_tracks_endpoint_lists_and_filters_by_class(
    settings: Settings, db: sqlite3.Connection
) -> None:
    client = client_with_tracks(settings, db)
    res = client.get("/videos/vid_a/tracks")
    assert res.status_code == 200
    body = res.json()
    assert [t["track_id"] for t in body] == [4, 3, 5]  # ordenado por t_start
    assert set(body[0]) == {"track_id", "cls", "t_start", "t_end", "best_frame_t"}
    cars = client.get("/videos/vid_a/tracks", params={"cls": "car"}).json()
    assert cars == [
        {"track_id": 3, "cls": "car", "t_start": 1.0, "t_end": 4.0, "best_frame_t": 2.5},
        {"track_id": 5, "cls": "car", "t_start": 6.0, "t_end": 8.0, "best_frame_t": 7.0},
    ]
    assert client.get("/videos/vid_a/tracks", params={"cls": "dog"}).json() == []
    assert client.get("/videos/vid_b/tracks").json() == []  # vídeo sem detect_track


def test_tracks_endpoint_404_for_unknown_video(settings: Settings, db: sqlite3.Connection) -> None:
    client = client_with_tracks(settings, db)
    res = client.get("/videos/nao_existe/tracks")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "VIDEO_NOT_FOUND"


def test_track_repo_replace_is_idempotent(db: sqlite3.Connection) -> None:
    VideoRepo(db).create("vid_a", source=VideoSource.UPLOAD, sha256="a" * 64)
    repo = TrackRepo(db)
    repo.replace("vid_a", TRACKS)
    repo.replace("vid_a", TRACKS[:1])
    assert [r["track_id"] for r in repo.tracks("vid_a")] == [3]
    assert repo.windows_by_video(["vid_a", "x"], ["CAR "]) == {"vid_a": [(1.0, 4.0)]}
    assert repo.windows_by_video(["vid_a"], []) == {}
