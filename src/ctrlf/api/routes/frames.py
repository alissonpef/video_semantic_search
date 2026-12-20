from __future__ import annotations

import re
import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from ctrlf.api.deps import get_db, get_settings
from ctrlf.config import Settings
from ctrlf.db.repo import MediaRepo
from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

router = APIRouter(tags=["frames"])
_FRAME_NAME = re.compile(r"^(?P<id>[A-Za-z0-9_]+)\.jpg$")


@router.get("/frames/{name}")
def get_frame(
    name: str,
    conn: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FileResponse:
    """Miniatura JPEG de um frame (``/frames/{frame_id}.jpg``). O caminho vem sempre do banco."""
    match = _FRAME_NAME.match(name)
    row = MediaRepo(conn).get_frame(match["id"]) if match else None
    path = settings.thumbs_dir / row["thumb_path"] if row else None
    if path is None or not path.is_file():
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            "Frame não encontrado.",
            hint="Use as thumbnail_url devolvidas por /search ou /videos/{id}/scenes.",
        )
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
