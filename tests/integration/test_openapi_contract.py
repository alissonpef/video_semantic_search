"""Contrato OpenAPI da API (PRD 3.3, seções 5.6 e 5.7; critério A3.3).

Compara ``create_app(...).openapi()`` com ``tests/fixtures/openapi.snapshot.json`` e
valida a presença de todos os endpoints e schemas obrigatórios da especificação.
"""

from __future__ import annotations

import difflib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.config import Settings

CONTRACT_DIR = Path(__file__).resolve().parent
SNAPSHOT_PATH = CONTRACT_DIR.parent / "fixtures" / "openapi.snapshot.json"
_PARAM_RE = re.compile(r"\{[^}]+\}")


def _current_schema() -> dict[str, Any]:
    settings = Settings(_env_file=None, ctrlf_fake_models=True)
    return create_app(settings).openapi()


def _serialize(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _normalize_path(path: str) -> str:
    """Troca nomes de parâmetros de rota por ``{}`` para comparar rotas por forma."""
    return _PARAM_RE.sub("{}", path)


# Tabela 5.7 do PRD (exceto /ui, que é HTML com include_in_schema=False).
REQUIRED_ENDPOINTS: set[tuple[str, str]] = {
    ("get", "/health"),
    ("post", "/videos/upload"),
    ("post", "/videos/youtube"),
    ("get", "/videos"),
    ("get", "/videos/{}"),
    ("get", "/videos/{}/stream"),
    ("delete", "/videos/{}"),
    ("get", "/jobs/{}"),
    ("get", "/jobs/{}/events"),
    ("post", "/jobs/{}:retry"),
    ("post", "/jobs/{}:cancel"),
    ("post", "/search"),
    ("get", "/frames/{}"),
    ("get", "/videos/{}/scenes"),
    ("get", "/videos/{}/transcript"),
    ("get", "/videos/{}/chapters"),
    ("post", "/videos/{}/chapters:regenerate"),
    ("post", "/similar"),
    ("post", "/identify"),
    ("get", "/videos/{}/tracks"),
    ("get", "/metrics"),
}

REQUIRED_SCHEMAS: set[str] = {
    "BBox",
    "Candidate",
    "Chapter",
    "ChaptersResponse",
    "FusionWeights",
    "IdentifyRequest",
    "IdentifyResponse",
    "IngestResponse",
    "JobError",
    "JobProgress",
    "JobStatus",
    "Modality",
    "SearchHit",
    "SearchLink",
    "SearchMode",
    "SearchRequest",
    "SearchResponse",
    "SimilarHit",
    "SimilarRequest",
    "SimilarResponse",
    "Stage",
    "VLMVerdict",
    "VideoOut",
    "VideoSource",
    "VideoStatus",
    "YouTubeIngestRequest",
}


def test_openapi_matches_snapshot() -> None:
    assert SNAPSHOT_PATH.is_file(), (
        f"Snapshot ausente: {SNAPSHOT_PATH}. Gere com: uv run ctrlf contract snapshot"
    )
    expected = SNAPSHOT_PATH.read_text(encoding="utf-8")
    assert b"\r\n" not in SNAPSHOT_PATH.read_bytes(), (
        "tests/fixtures/openapi.snapshot.json deve usar fins de linha LF (\\n); "
        "regenere com: uv run ctrlf contract snapshot"
    )
    actual = _serialize(_current_schema())
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="openapi.snapshot.json",
                tofile="openapi (atual)",
                n=2,
            )
        )
        preview = diff[:3000] + ("\n... (diff truncado)" if len(diff) > 3000 else "")
        raise AssertionError(
            "O schema OpenAPI divergiu de tests/fixtures/openapi.snapshot.json.\n"
            "- Se a mudança NÃO foi intencional, corrija o código da API.\n"
            "- Se a mudança FOI intencional e revisada contra docs/architecture.md, atualize "
            "conscientemente rodando:\n"
            "    uv run ctrlf contract snapshot\n\n"
            f"{preview}"
        )


def test_required_prd_endpoints_and_schemas_present() -> None:
    schema = _current_schema()
    found: set[tuple[str, str]] = set()
    for path, methods in schema.get("paths", {}).items():
        norm = _normalize_path(path)
        for method in methods:
            if method.lower() in {"get", "post", "put", "patch", "delete"}:
                found.add((method.lower(), norm))
    missing_endpoints = sorted(REQUIRED_ENDPOINTS - found)
    assert missing_endpoints == [], f"Endpoints do PRD ausentes do OpenAPI: {missing_endpoints}"

    schemas = set(schema.get("components", {}).get("schemas", {}))
    missing_schemas = sorted(REQUIRED_SCHEMAS - schemas)
    assert missing_schemas == [], f"Schemas do PRD ausentes do OpenAPI: {missing_schemas}"


def test_ui_route_available_outside_openapi(tmp_path: Path) -> None:
    """``GET /ui`` (PRD 5.7) serve HTML estático fora do OpenAPI."""
    settings = Settings(_env_file=None, ctrlf_fake_models=True, data_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        res = client.get("/ui")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]


def test_update_openapi_snapshot_help_does_not_overwrite() -> None:
    """Regressão: ``update_openapi_snapshot.py --help`` não deve sobrescrever o snapshot."""

    before = SNAPSHOT_PATH.stat().st_mtime_ns
    proc = subprocess.run(
        [sys.executable, "-m", "ctrlf.cli", "contract", "snapshot", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "openapi.snapshot.json" in proc.stdout
    assert SNAPSHOT_PATH.stat().st_mtime_ns == before
