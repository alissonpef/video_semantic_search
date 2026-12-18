from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ctrlf.db.sqlite import available_migrations, connect, migrate, open_database

EXPECTED_TABLES = {
    "schema_migrations",
    "videos",
    "jobs",
    "scenes",
    "frames",
    "transcript_segments",
    "speech_windows",
    "detections",
    "tracks",
    "chapters",
    "identifications",
    "vlm_usage",
}


def tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table')").fetchall()
    return {r[0] for r in rows}


def test_all_prd_tables_and_fts_exist(tmp_path: Path) -> None:
    conn = open_database(tmp_path / "t.db")
    names = tables(conn)
    assert names >= EXPECTED_TABLES
    assert "transcript_fts" in names
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_migrate_is_idempotent(tmp_path: Path) -> None:
    conn = connect(tmp_path / "t.db")
    assert migrate(conn) == [1, 2]
    assert migrate(conn) == []
    assert conn.execute("SELECT version FROM schema_migrations").fetchall()[0][0] == 1
    assert len(conn.execute("SELECT * FROM schema_migrations").fetchall()) == 2


def test_migrations_are_numbered_and_start_at_one() -> None:
    versions = [v for v, _ in available_migrations()]
    assert versions[0] == 1
    assert versions == sorted(set(versions))


def _video(conn: sqlite3.Connection, vid: str = "vid_a") -> None:
    conn.execute("INSERT INTO videos(id, source) VALUES (?, 'upload')", (vid,))


def test_fts_triggers_keep_index_in_sync(tmp_path: Path) -> None:
    conn = open_database(tmp_path / "t.db")
    _video(conn)
    conn.execute(
        "INSERT INTO transcript_segments(video_id,t_start,t_end,text,source)"
        " VALUES ('vid_a',0,2,'o gradiente descendente','asr')"
    )
    hit = "SELECT rowid FROM transcript_fts WHERE transcript_fts MATCH ?"
    assert conn.execute(hit, ('"gradiente"',)).fetchall()
    conn.execute("UPDATE transcript_segments SET text='taxa de aprendizado' WHERE id=1")
    assert not conn.execute(hit, ('"gradiente"',)).fetchall()
    assert conn.execute(hit, ('"aprendizado"',)).fetchall()
    conn.execute("DELETE FROM transcript_segments WHERE id=1")
    assert not conn.execute(hit, ('"aprendizado"',)).fetchall()


def test_fts_ignores_diacritics(tmp_path: Path) -> None:
    conn = open_database(tmp_path / "t.db")
    _video(conn)
    conn.execute(
        "INSERT INTO transcript_segments(video_id,t_start,t_end,text,source)"
        " VALUES ('vid_a',0,2,'explicação de otimização','asr')"
    )
    rows = conn.execute(
        "SELECT rowid FROM transcript_fts WHERE transcript_fts MATCH ?", ('"otimizacao"',)
    ).fetchall()
    assert rows


def test_delete_video_cascades(tmp_path: Path) -> None:
    conn = open_database(tmp_path / "t.db")
    _video(conn)
    conn.execute("INSERT INTO scenes(video_id,idx,t_start,t_end) VALUES ('vid_a',0,0,4)")
    conn.execute(
        "INSERT INTO jobs(id,video_id,kind,status,payload_json)"
        " VALUES ('job_a','vid_a','index_video','queued','{}')"
    )
    conn.execute("DELETE FROM videos WHERE id='vid_a'")
    assert conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO videos(id, source) VALUES ('v', 'tiktok')",
        "INSERT INTO scenes(video_id,idx,t_start,t_end) VALUES ('vid_a',0,5,5)",
        "INSERT INTO jobs(id,video_id,kind,status,payload_json,progress)"
        " VALUES ('j','vid_a','index_video','queued','{}',1.5)",
    ],
)
def test_check_constraints_reject_bad_rows(tmp_path: Path, sql: str) -> None:
    conn = open_database(tmp_path / "t.db")
    _video(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(sql)
