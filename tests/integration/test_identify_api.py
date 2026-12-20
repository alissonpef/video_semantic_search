"""``POST /identify``, feedback e recortes pela API (modo fake: detector/embedders/VLM fakes)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.db.repo_identify import IdentificationRepo
from ctrlf.db.sqlite import open_database
from ctrlf.pipeline.stages import Runtime
from ctrlf.schemas.identify import IdentifyResponse
from ctrlf.schemas.primitives import new_video_id
from ctrlf.schemas.videos import VideoSource, VideoStatus
from tests.integration.conftest import VIDEO


@pytest.fixture
def client(settings: Settings, rt: Runtime) -> Iterator[TestClient]:
    services = Services(settings, bus=rt.bus, store=rt.store)
    with TestClient(create_app(settings, services=services)) as c:
        yield c


def add_video(
    settings: Settings, *, status: VideoStatus = VideoStatus.READY, cloud: bool = False
) -> str:
    assert settings.sqlite_path is not None
    conn = open_database(settings.sqlite_path)
    try:
        video_id = new_video_id()
        repo = VideoRepo(conn)
        repo.create(
            video_id, source=VideoSource.UPLOAD, file_path=str(VIDEO), cloud_vlm_allowed=cloud
        )
        repo.update_probe(
            video_id, duration_s=12.0, fps=10.0, width=320, height=240, has_audio=False
        )
        repo.set_status(video_id, status)
        return video_id
    finally:
        conn.close()


def test_identify_endpoint_feedback_and_crop(client: TestClient, settings: Settings) -> None:
    vid = add_video(settings)
    res = client.post("/identify", json={"video_id": vid, "t": 5.0, "x": 0.5, "y": 0.5})
    assert res.status_code == 200, res.text
    body = IdentifyResponse.model_validate(res.json())
    assert body.box_source == "detector" and body.detector_class == "cup"
    assert len(body.candidates) == 5 and body.confidence_level in ("alta", "media", "baixa")
    assert 0 <= body.confidence <= 1 and body.calibrated is False
    assert body.vlm is None  # FakeVLM devolve {} → fora do schema → só zero-shot
    assert any("did not match schema" in w for w in body.warnings)
    assert [link.engine for link in body.search_links] == ["google", "bing", "duckduckgo"]

    crop = client.get(body.crop_url)
    assert crop.status_code == 200 and crop.headers["content-type"] == "image/jpeg"
    assert crop.content[:2] == b"\xff\xd8"

    fb = client.post(f"/identify/{body.id}/feedback", json={"feedback": "wrong"})
    assert fb.status_code == 200 and fb.json() == {"id": body.id, "user_feedback": "wrong"}
    assert settings.sqlite_path is not None
    conn = open_database(settings.sqlite_path)
    try:
        assert IdentificationRepo(conn).get(body.id)["user_feedback"] == "wrong"
    finally:
        conn.close()
    assert (
        client.post(f"/identify/{body.id}/feedback", json={"feedback": "talvez"}).status_code == 422
    )
    assert (
        client.post("/identify/idf_000000000000/feedback", json={"feedback": "correct"}).status_code
        == 404
    )
    assert client.get("/crops/idf_000000000000.jpg").status_code == 404
    assert client.get("/crops/..%2Fsecret.jpg").status_code == 404


def test_identify_error_codes(client: TestClient, settings: Settings) -> None:
    missing = client.post(
        "/identify", json={"video_id": "vid_000000000000", "t": 0, "x": 0.5, "y": 0.5}
    )
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "VIDEO_NOT_FOUND"

    vid = add_video(settings)
    cloud = client.post(
        "/identify", json={"video_id": vid, "t": 0, "x": 0.5, "y": 0.5, "provider": "gemini"}
    )
    assert cloud.status_code == 403 and cloud.json()["error"]["code"] == "CLOUD_NOT_ALLOWED"

    pending = add_video(settings, status=VideoStatus.INDEXING)
    busy = client.post("/identify", json={"video_id": pending, "t": 0, "x": 0.5, "y": 0.5})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "VIDEO_NOT_READY"

    bad = client.post("/identify", json={"video_id": vid, "t": 0, "x": 1.5, "y": 0.5})
    assert bad.status_code == 422


def test_identify_gemini_with_optin_but_no_key_returns_warning(
    client: TestClient, settings: Settings
) -> None:
    vid = add_video(settings, cloud=True)
    res = client.post(
        "/identify", json={"video_id": vid, "t": 1, "x": 0.5, "y": 0.5, "provider": "gemini"}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["vlm"] is None
    assert any("GEMINI_API_KEY missing" in w for w in body["warnings"])
