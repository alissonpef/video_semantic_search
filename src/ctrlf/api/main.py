"""FastAPI application factory: ``uvicorn ctrlf.api.main:create_app --factory``."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ctrlf import __version__
from ctrlf.api.limits import UploadSizeLimit
from ctrlf.api.routes import chapters as chapters_routes
from ctrlf.api.routes import frames, health, jobs, search, videos
from ctrlf.api.routes import identify as identify_routes
from ctrlf.api.routes import metrics as metrics_routes
from ctrlf.api.routes import similar as similar_routes
from ctrlf.api.routes import tracks as tracks_routes
from ctrlf.api.services import Services
from ctrlf.config import Settings, get_settings
from ctrlf.db.sqlite import open_database
from ctrlf.errors import AppError
from ctrlf.logging import configure_logging
from ctrlf.schemas.primitives import ErrorCode

log = logging.getLogger(__name__)
_BUNDLED_UI = Path(__file__).resolve().parents[1] / "ui" / "dist"
_CHECKOUT_UI = Path(__file__).resolve().parents[3] / "frontend" / "dist"
UI_DIST = _CHECKOUT_UI if _CHECKOUT_UI.is_dir() else _BUNDLED_UI


def _build_lifespan(
    settings: Settings, services: Services
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if settings.sqlite_path is None:
            raise ValueError("SQLite path must be configured")
        open_database(settings.sqlite_path).close()  # apply pending migrations
        threading.Thread(target=services.warm_up, name="warm-up", daemon=True).start()
        yield

    return lifespan


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(exc.to_response().model_dump(mode="json"), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        """Every 5xx returns ``ErrorResponse`` (e.g., Chroma down when initializing search)."""
        log.error("unexpected error in %s %s", request.method, request.url.path, exc_info=exc)
        error = AppError(
            ErrorCode.STAGE_FAILED,
            f"Internal error: {type(exc).__name__}.",
            hint="Check GET /health and the API logs.",
        )
        return JSONResponse(error.to_response().model_dump(mode="json"), status_code=500)


def _register_ui_routes(app: FastAPI, settings: Settings) -> None:
    @app.get("/ui", include_in_schema=False)
    def ui() -> FileResponse:
        index = UI_DIST / "index.html"
        if not index.is_file():
            raise HTTPException(
                status_code=503,
                detail="The web UI is unavailable. Run npm ci and npm run build in frontend/.",
            )
        return FileResponse(index, media_type="text/html")

    @app.get("/ui/config.json", include_in_schema=False)
    def ui_config() -> dict[str, bool]:
        """Options the UI needs to decide what to display (e.g., YouTube URL input)."""
        return {"youtube_enabled": settings.enable_youtube_ingest}

    app.mount("/ui/static", StaticFiles(directory=UI_DIST, check_dir=False), name="ui-static")


def create_app(
    settings: Settings | None = None,
    health_checks: dict[str, Callable[[Settings], str]] | None = None,
    services: Services | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    services = services or Services(settings)
    configure_logging()
    app = FastAPI(
        title="Ctrl+F for Videos",
        version=__version__,
        lifespan=_build_lifespan(settings, services),
    )
    app.state.settings = settings
    app.state.services = services
    app.state.health_checks = health_checks or health.DEFAULT_CHECKS
    app.add_middleware(UploadSizeLimit, max_bytes=settings.max_upload_mb << 20)
    _register_error_handlers(app)
    for router in (
        health.router,
        videos.router,
        jobs.router,
        frames.router,
        search.router,
        tracks_routes.router,
        identify_routes.router,
        metrics_routes.router,
        chapters_routes.router,
        similar_routes.router,
    ):
        app.include_router(router)
    _register_ui_routes(app, settings)
    return app
