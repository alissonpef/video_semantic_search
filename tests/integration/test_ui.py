from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ctrlf.api import main
from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue


def make_client(settings: Settings, rt: Runtime, **update: object) -> TestClient:
    s = settings.model_copy(update=update)
    return TestClient(create_app(s, services=Services(s, queue=InlineQueue(), store=rt.store)))


@pytest.mark.skipif(not (main.UI_DIST / "index.html").is_file(), reason="gere o build do frontend")
def test_ui_page_and_assets_are_served(settings: Settings, rt: Runtime) -> None:
    client = make_client(settings, rt)
    page = client.get("/ui")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert '<div id="root"></div>' in page.text
    assets = re.findall(r'(?:src|href)="(/ui/static/assets/[^"]+)"', page.text)
    assert {Path(asset).suffix for asset in assets} >= {".js", ".css"}
    for asset in assets:
        response = client.get(asset)
        assert response.status_code == 200 and response.content
        media_type = response.headers["content-type"].split(";")[0]
        if asset.endswith(".css"):
            assert media_type == "text/css"
        else:
            assert media_type in {"text/javascript", "application/javascript"}


def test_ui_explains_missing_build(
    settings: Settings, rt: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "UI_DIST", tmp_path / "missing")
    response = make_client(settings, rt).get("/ui")
    assert response.status_code == 503
    assert "npm run build" in response.json()["detail"]


def test_ui_config_reflects_youtube_flag(settings: Settings, rt: Runtime) -> None:
    assert make_client(settings, rt).get("/ui/config.json").json() == {"youtube_enabled": False}
    on = make_client(settings, rt, enable_youtube_ingest=True)
    assert on.get("/ui/config.json").json() == {"youtube_enabled": True}
