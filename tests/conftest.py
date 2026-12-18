from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ctrlf.config import Settings
from ctrlf.db.sqlite import open_database

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isola os testes de variáveis do ambiente/.env do desenvolvedor."""
    for name in list(__import__("os").environ):
        upper = name.upper()
        if upper.startswith(("CTRLF_", "GEMINI_", "OLLAMA_", "VLM_", "FUSION_")) or upper in {
            "DATA_DIR",
            "SQLITE_PATH",
            "VISUAL_FPS",
            "DETECT_FPS",
            "WHISPER_MODEL",
            "WHISPER_COMPUTE",
            "ENABLE_YOUTUBE_INGEST",
            "MAX_VIDEO_MINUTES",
            "MAX_UPLOAD_MB",
            "REDIS_URL",
            "CHROMA_HOST",
            "CHROMA_PORT",
            "ASR_ENGINE",
            "RRF_K",
            "TEMPORAL_NMS_S",
            "FRAME_DEDUP_COS",
            "DETECT_CONF",
            "MLFLOW_TRACKING_URI",
            "YTDLP_COOKIES_FILE",
            "MODELS_YAML",
        }:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", ctrlf_fake_models=True)


@pytest.fixture
def db(settings: Settings) -> Iterator[sqlite3.Connection]:
    assert settings.sqlite_path is not None
    conn = open_database(settings.sqlite_path)
    yield conn
    conn.close()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark integration tests based on their position in the test tree."""
    integration = ROOT / "tests" / "integration"
    for item in items:
        if item.path.is_relative_to(integration):
            item.add_marker(pytest.mark.integration)
