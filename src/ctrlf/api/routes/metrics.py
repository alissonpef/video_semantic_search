"""``GET /metrics``: texto Prometheus (PRD 5.7)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST

from ctrlf.api.deps import get_services
from ctrlf.api.services import Services
from ctrlf.observability import app_metrics

router = APIRouter(tags=["metrics"])


@router.get("/metrics", response_class=Response)
def metrics(services: Annotated[Services, Depends(get_services)]) -> Response:
    return Response(app_metrics(services).render(), media_type=CONTENT_TYPE_LATEST)
