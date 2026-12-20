"""Erros de aplicação mapeados para o contrato ``ErrorResponse`` (seção 5.6)."""

from __future__ import annotations

from ctrlf.schemas.primitives import ErrorBody, ErrorCode, ErrorResponse

HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.UNSUPPORTED_MEDIA: 415,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.DURATION_EXCEEDED: 422,
    ErrorCode.YOUTUBE_DISABLED: 403,
    ErrorCode.YOUTUBE_PLAYLIST_NOT_ALLOWED: 422,
    ErrorCode.YOUTUBE_BOT_CHECK: 502,
    ErrorCode.YOUTUBE_UNAVAILABLE: 502,
    ErrorCode.YOUTUBE_JS_RUNTIME_MISSING: 502,
    ErrorCode.VIDEO_NOT_FOUND: 404,
    ErrorCode.VIDEO_NOT_READY: 409,
    ErrorCode.JOB_NOT_FOUND: 404,
    ErrorCode.STAGE_FAILED: 500,
    ErrorCode.VLM_UNAVAILABLE: 503,
    ErrorCode.VLM_RATE_LIMITED: 429,
    ErrorCode.CLOUD_NOT_ALLOWED: 403,
}


class AppError(Exception):
    """Erro de domínio com código estável, mensagem e dica acionável."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        hint: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.status_code = status_code or HTTP_STATUS.get(code, 500)

    def to_response(self) -> ErrorResponse:
        return ErrorResponse(error=ErrorBody(code=self.code, message=self.message, hint=self.hint))
