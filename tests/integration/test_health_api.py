from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ctrlf.api import deps
from ctrlf.api.deps import check_sqlite
from ctrlf.api.main import create_app
from ctrlf.config import Settings


def client(settings: Settings, **checks: str) -> TestClient:
    fns = {name: (lambda _s, v=value: v) for name, value in checks.items()}
    return TestClient(create_app(settings, health_checks=fns))


def test_health_ok(settings: Settings) -> None:
    with client(settings, sqlite="ok", redis="ok", chroma="ok") as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "version": "0.1.0",
        "profile": "cpu",
        "deps": {"sqlite": "ok", "redis": "ok", "chroma": "ok"},
        "fake_models": True,
    }


def test_health_degraded_returns_503(settings: Settings) -> None:
    with client(settings, sqlite="ok", redis="error", chroma="ok") as c:
        r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"
    assert r.json()["deps"]["redis"] == "error"


def test_startup_applies_migrations(settings: Settings) -> None:
    assert settings.sqlite_path is not None
    with client(settings, sqlite="ok"):
        pass
    assert settings.sqlite_path.exists()


def test_real_sqlite_check(settings: Settings) -> None:

    with client(settings, sqlite="ok"):
        assert check_sqlite(settings) == "ok"


def test_sqlite_check_reports_error_on_unusable_path(settings: Settings, tmp_path) -> None:
    """Regressão: um OSError (ex.: diretório pai é um arquivo / volume sem permissão) escapava
    do check e virava 500 em vez de deps.sqlite="error" (503 degraded)."""

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    broken = settings.model_copy(update={"sqlite_path": blocker / "sqlite" / "ctrlf.db"})
    assert check_sqlite(broken) == "error"


@pytest.mark.parametrize("fn", ["check_redis", "check_chroma"])
def test_unreachable_services_report_error(settings: Settings, fn: str) -> None:

    unreachable = settings.model_copy(
        update={"redis_url": "redis://127.0.0.1:1/0", "chroma_host": "127.0.0.1", "chroma_port": 1}
    )
    assert getattr(deps, fn)(unreachable) == "error"
