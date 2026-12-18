"""Dependências compartilhadas da API (settings, banco, checagem de serviços)."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from http import HTTPStatus

import httpx
import redis
from fastapi import Request

from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.sqlite import connect

log = logging.getLogger(__name__)

CHECK_TIMEOUT_S = 1.0


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    """Uma conexão por requisição (SQLite não deve ser compartilhado entre threads)."""
    settings: Settings = request.app.state.settings
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    conn = connect(settings.sqlite_path)
    try:
        yield conn
    finally:
        conn.close()


def check_sqlite(settings: Settings) -> str:
    if not (settings.sqlite_path is not None):
        raise ValueError("SQLite path must be configured")
    try:
        conn = connect(settings.sqlite_path)
        try:
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:  # OSError: volume ausente/sem permissão (mkdir)
        log.warning("sqlite indisponível: %s", exc)
        return "error"
    else:
        return "ok"


def check_redis(settings: Settings) -> str:
    try:
        client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=CHECK_TIMEOUT_S,
            socket_timeout=CHECK_TIMEOUT_S,
        )
        client.ping()
    except (redis.RedisError, OSError) as exc:
        log.warning("redis indisponível: %s", exc)
        return "error"
    else:
        return "ok"


def check_chroma(settings: Settings) -> str:
    url = f"http://{settings.chroma_host}:{settings.chroma_port}/api/v2/heartbeat"
    try:
        response = httpx.get(url, timeout=CHECK_TIMEOUT_S)
    except httpx.HTTPError as exc:
        log.warning("chroma indisponível: %s", exc)
        return "error"
    else:
        return "ok" if response.status_code == HTTPStatus.OK else "error"
