"""Conexão SQLite (WAL) e runner de migrations idempotente."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_MIGRATION_NAME = re.compile(r"^(?P<version>\d{4})_.+\.sql$")
BUSY_TIMEOUT_MS = 5000  # R-12: api e worker compartilham o arquivo


def connect(path: str | Path, *, check_same_thread: bool = False) -> sqlite3.Connection:
    """Abre uma conexão com os PRAGMAs do projeto (WAL, FK, busy_timeout)."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path), timeout=BUSY_TIMEOUT_MS / 1000, check_same_thread=check_same_thread
    )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def available_migrations(directory: Path = MIGRATIONS_DIR) -> list[tuple[int, Path]]:
    found = []
    for file in sorted(directory.glob("*.sql")):
        match = _MIGRATION_NAME.match(file.name)
        if match:
            found.append((int(match.group("version")), file))
    return found


def applied_versions(conn: sqlite3.Connection) -> set[int]:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if not exists:
        return set()
    return {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}


def migrate(conn: sqlite3.Connection, directory: Path = MIGRATIONS_DIR) -> list[int]:
    """Aplica as migrations pendentes, em ordem. Retorna as versões aplicadas agora."""
    done = applied_versions(conn)
    newly_applied: list[int] = []
    for version, file in available_migrations(directory):
        if version in done:
            continue
        conn.executescript(file.read_text(encoding="utf-8"))
        conn.execute("INSERT OR IGNORE INTO schema_migrations(version) VALUES (?)", (version,))
        conn.commit()
        newly_applied.append(version)
    return newly_applied


def open_database(path: str | Path) -> sqlite3.Connection:
    """Conecta e garante o schema atualizado."""
    conn = connect(path)
    migrate(conn)
    return conn
