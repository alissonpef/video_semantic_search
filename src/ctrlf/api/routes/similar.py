"""``POST /similar`` (RF-22)."""

from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends

from ctrlf.api.deps import get_db, get_services
from ctrlf.api.services import Services
from ctrlf.schemas.similar import SimilarRequest, SimilarResponse
from ctrlf.search.similar import find_similar

router = APIRouter(tags=["similar"])


@router.post("/similar", response_model=SimilarResponse)
def similar(
    req: SimilarRequest,
    conn: Annotated[sqlite3.Connection, Depends(get_db)],
    services: Annotated[Services, Depends(get_services)],
) -> SimilarResponse:
    return find_similar(conn, services.store, req)
