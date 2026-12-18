"""Regenera ``tests/fixtures/openapi.snapshot.json`` conscientemente (PRD 3.3).

Só execute este script quando uma mudança de contrato OpenAPI for **intencional** e
revisada contra ``docs/architecture.md`` (seções 5.6 e 5.7). Se o teste de contrato falhar sem
mudança intencional, corrija o código da API em vez de atualizar o snapshot.

Uso::

    uv run ctrlf contract snapshot
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic_settings import SettingsConfigDict

from ctrlf.api.main import create_app
from ctrlf.cli_output import write_message
from ctrlf.config import Settings

ROOT = Path.cwd()
SNAPSHOT_PATH = ROOT / "tests" / "fixtures" / "openapi.snapshot.json"


class _SnapshotSettings(Settings):
    model_config = SettingsConfigDict(env_file=None)


def build_openapi_schema() -> dict[str, Any]:
    """Schema OpenAPI determinístico, independente do ``.env`` ou ambiente local."""
    settings = _SnapshotSettings(ctrlf_fake_models=True)
    return create_app(settings).openapi()


def serialize_schema(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Regenera tests/fixtures/openapi.snapshot.json após revisão intencional "
            "de contrato contra docs/architecture.md."
        )
    )
    parser.parse_args(argv)
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(
        serialize_schema(build_openapi_schema()), encoding="utf-8", newline="\n"
    )
    write_message(f"Snapshot OpenAPI atualizado em {SNAPSHOT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
