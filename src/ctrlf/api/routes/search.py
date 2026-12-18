from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from ctrlf.api.deps import get_services
from ctrlf.api.services import Services
from ctrlf.observability import app_metrics
from ctrlf.schemas.search import SearchRequest, SearchResponse

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search(
    req: SearchRequest, services: Annotated[Services, Depends(get_services)]
) -> SearchResponse:
    response = services.search.search(req)
    app_metrics(services).observe_search(req.mode.value, response.latency_ms / 1000.0)
    return response
