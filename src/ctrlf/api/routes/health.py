from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ctrlf import __version__
from ctrlf.api import deps
from ctrlf.config import Settings
from ctrlf.schemas.primitives import HealthResponse

router = APIRouter(tags=["health"])

HEALTH_DEADLINE_S = 2.5  # RNF-07: um serviço lento não pode travar o endpoint


def run_checks(settings: Settings, checks: dict[str, Callable[[Settings], str]]) -> dict[str, str]:
    """Roda as checagens em paralelo, com prazo total; as que estouram o prazo contam como erro."""
    pool = ThreadPoolExecutor(max_workers=max(1, len(checks)), thread_name_prefix="health")
    try:
        futures = {name: pool.submit(check, settings) for name, check in checks.items()}
        wait(futures.values(), timeout=HEALTH_DEADLINE_S)
        return {
            name: (fut.result() if fut.done() and fut.exception() is None else "error")
            for name, fut in futures.items()
        }
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> JSONResponse:
    settings = request.app.state.settings
    checks = request.app.state.health_checks
    deps_status = run_checks(settings, checks)
    ok = all(value == "ok" for value in deps_status.values())
    body = HealthResponse(
        status="ok" if ok else "degraded",
        version=__version__,
        profile=settings.profile,
        deps=deps_status,
        fake_models=settings.fake_models,
    )
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


DEFAULT_CHECKS = {
    "sqlite": deps.check_sqlite,
    "redis": deps.check_redis,
    "chroma": deps.check_chroma,
}
