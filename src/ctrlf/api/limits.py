"""Recusa uploads acima de ``MAX_UPLOAD_MB`` antes de o corpo ser lido.

O parser multipart do Starlette grava o arquivo inteiro num temporário antes de chamar a rota;
sem este filtro, um upload de 10 GB ocuparia o disco inteiro só para então receber 413.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

UPLOAD_PATH = "/videos/upload"
MULTIPART_SLACK_BYTES = 1 << 20  # boundaries, cabeçalhos das partes e o campo "options"


class UploadSizeLimit:
    """Middleware ASGI: 413 ``FILE_TOO_LARGE`` quando o ``Content-Length`` já excede o limite.

    Corpos sem ``Content-Length`` (chunked) seguem para a rota, que conta os bytes ao gravar.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] == UPLOAD_PATH:
            length = _content_length(scope)
            if length is not None and length > self.max_bytes + MULTIPART_SLACK_BYTES:
                error = AppError(
                    ErrorCode.FILE_TOO_LARGE,
                    f"O arquivo excede o limite de {self.max_bytes // (1024 * 1024)} MB.",
                    hint="Reduza o arquivo ou aumente MAX_UPLOAD_MB.",
                )
                response = JSONResponse(
                    error.to_response().model_dump(mode="json"),
                    status_code=error.status_code,
                    headers={"Connection": "close"},  # o corpo não foi lido
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None
