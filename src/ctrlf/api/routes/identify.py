"""Identificação de objeto (PRD 5.7/5.13): ``POST /identify``, feedback 👍/👎 e recortes."""

from __future__ import annotations

import re
import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from ctrlf.api.deps import get_db, get_services, get_settings
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo_identify import IdentificationRepo
from ctrlf.detect import get_detector
from ctrlf.errors import AppError
from ctrlf.observability import app_metrics
from ctrlf.schemas.identify import (
    IdentifyFeedback,
    IdentifyFeedbackResponse,
    IdentifyRequest,
    IdentifyResponse,
)
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.vlm import get_vlm_chain
from ctrlf.vlm.identify import IdentifyService, build_identify_service, crop_path

router = APIRouter(tags=["identify"])
_CROP_NAME = re.compile(r"^(?P<id>idf_[0-9a-f]{12})\.jpg$")

DbDep = Annotated[sqlite3.Connection, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
ServicesDep = Annotated[Services, Depends(get_services)]


def identify_service(services: Services) -> IdentifyService:
    """Criado uma vez por processo; o detector é compartilhado pelo nome ``"detector"``."""

    def build() -> IdentifyService:
        settings = services.settings
        detector = services.get("detector", lambda: get_detector(settings))
        metrics = app_metrics(services)
        chain = services.get(
            "vlm_chain", lambda: get_vlm_chain(settings, on_outcome=metrics.observe_vlm)
        )
        return build_identify_service(settings, detector=detector, chain=chain)

    return services.get("identify", build)


def _not_found() -> AppError:
    return AppError(
        ErrorCode.VIDEO_NOT_FOUND,
        "Identificação não encontrada.",
        hint="Use o id devolvido por POST /identify.",
    )


@router.post("/identify", response_model=IdentifyResponse)
def identify(req: IdentifyRequest, conn: DbDep, services: ServicesDep) -> IdentifyResponse:
    return identify_service(services).identify(conn, req)


@router.post("/identify/{ident_id}/feedback", response_model=IdentifyFeedbackResponse)
def identify_feedback(
    ident_id: str, body: IdentifyFeedback, conn: DbDep
) -> IdentifyFeedbackResponse:
    """Rota aditiva (D-ADR): grava 👍 (``correct``) / 👎 (``wrong``) em ``user_feedback``."""
    if not IdentificationRepo(conn).set_feedback(ident_id, body.feedback):
        raise _not_found()
    return IdentifyFeedbackResponse(id=ident_id, user_feedback=body.feedback)


@router.get("/crops/{name}")
def get_crop(name: str, conn: DbDep, settings: SettingsDep) -> FileResponse:
    """Recorte JPEG de uma identificação (``crop_url``). O caminho vem sempre do banco."""
    match = _CROP_NAME.match(name)
    row = IdentificationRepo(conn).get(match["id"]) if match else None
    path = crop_path(settings, row["video_id"], row["id"]) if row else None
    if path is None or not path.is_file():
        raise _not_found()
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
