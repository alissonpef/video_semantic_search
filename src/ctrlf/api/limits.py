"""Reject uploads larger than ``MAX_UPLOAD_MB`` before the request body is read.

Starlette's multipart parser writes the entire file to a temporary file before calling the route;
without this filter, a 10 GB upload would fill the disk only to receive 413.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

UPLOAD_PATH = "/videos/upload"
MULTIPART_SLACK_BYTES = 1 << 20  # boundaries, part headers, and the "options" field


class UploadSizeLimit:
    """ASGI middleware: 413 ``FILE_TOO_LARGE`` when ``Content-Length`` already exceeds the limit.

    Bodies without ``Content-Length`` (chunked) proceed to the route, which counts written bytes.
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
                    f"File exceeds the {self.max_bytes // (1024 * 1024)} MB limit.",
                    hint="Reduce the file size or increase MAX_UPLOAD_MB.",
                )
                response = JSONResponse(
                    error.to_response().model_dump(mode="json"),
                    status_code=error.status_code,
                    headers={"Connection": "close"},  # request body was not read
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
