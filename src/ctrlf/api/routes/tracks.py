"""Tracks de objetos de um vídeo (PRD 5.7, RF-25): ``GET /videos/{id}/tracks?cls=car``."""

from __future__ import annotations

import sqlite3
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from ctrlf.api.deps import get_db
from ctrlf.db.repo import VideoRepo
from ctrlf.db.repo_tracks import TrackRepo
from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

router = APIRouter(tags=["videos"])
DbDep = Annotated[sqlite3.Connection, Depends(get_db)]


@router.get("/videos/{video_id}/tracks")
def video_tracks(
    video_id: str,
    conn: DbDep,
    cls: Annotated[str | None, Query(max_length=64, description="Classe COCO, ex.: car")] = None,
) -> list[dict[str, Any]]:
    if VideoRepo(conn).get(video_id) is None:
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            f"Vídeo {video_id} não encontrado.",
            hint="Liste os vídeos disponíveis em GET /videos.",
        )
    return [
        {
            "track_id": r["track_id"],
            "cls": r["cls"],
            "t_start": r["t_start"],
            "t_end": r["t_end"],
            "best_frame_t": r["best_frame_t"],
        }
        for r in TrackRepo(conn).tracks(video_id, cls)
    ]
