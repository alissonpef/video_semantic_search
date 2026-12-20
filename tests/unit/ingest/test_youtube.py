from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest

from ctrlf.config import Settings
from ctrlf.errors import AppError
from ctrlf.ingest.youtube import (
    FORMAT,
    RETRY_DELAYS_S,
    classify_error,
    download_youtube,
    parse_youtube_url,
)
from ctrlf.schemas.primitives import ErrorCode

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        URL,
        "https://youtu.be/dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL1234567890",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
def test_parse_accepts_single_video_urls(url: str) -> None:
    assert parse_youtube_url(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/@canal",
        "https://www.youtube.com/channel/UC1234567890123456789012",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=curto",
        "https://youtu.be/",
    ],
)
def test_parse_rejects_playlists_channels_and_malformed(url: str) -> None:
    with pytest.raises(AppError) as exc:
        parse_youtube_url(url)
    assert exc.value.code is ErrorCode.YOUTUBE_PLAYLIST_NOT_ALLOWED and exc.value.status_code == 422


@pytest.mark.parametrize(
    "url", ["https://vimeo.com/123", "https://evil.example/watch?v=dQw4w9WgXcQ"]
)
def test_parse_rejects_other_hosts(url: str) -> None:
    with pytest.raises(AppError) as exc:
        parse_youtube_url(url)
    assert exc.value.status_code == 422


@pytest.mark.parametrize(
    ("message", "code", "retry"),
    [
        ("ERROR: Sign in to confirm you're not a bot", ErrorCode.YOUTUBE_BOT_CHECK, False),
        ("HTTP Error 403: Forbidden", ErrorCode.YOUTUBE_BOT_CHECK, False),
        ("Video unavailable. This video is private", ErrorCode.YOUTUBE_UNAVAILABLE, False),
        (
            "No supported JavaScript runtime could be found",
            ErrorCode.YOUTUBE_JS_RUNTIME_MISSING,
            False,
        ),
        (
            "Unable to download webpage: <urlopen error timed out>",
            ErrorCode.YOUTUBE_UNAVAILABLE,
            True,
        ),
        ("algo desconhecido", ErrorCode.YOUTUBE_UNAVAILABLE, False),
    ],
)
def test_classify_error(message: str, code: ErrorCode, retry: bool) -> None:
    assert classify_error(message) == (code, retry)


class FakeYDL:
    """Simula yt_dlp.YoutubeDL; ``script`` define o que cada chamada devolve ou levanta."""

    instances: ClassVar[list[FakeYDL]] = []
    script: ClassVar[list[Any]] = []

    def __init__(self, opts: dict[str, Any]) -> None:
        self.opts = opts
        FakeYDL.instances.append(self)

    def __enter__(self) -> FakeYDL:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def extract_info(self, url: str, download: bool) -> Any:
        item = FakeYDL.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if download and isinstance(item, dict) and "write" in item:
            Path(item["write"]).write_bytes(b"mp4")
        return item


@pytest.fixture(autouse=True)
def _reset() -> None:
    FakeYDL.instances, FakeYDL.script = [], []


def run(tmp_path: Path, settings: Settings, sleeps: list[float] | None = None) -> Any:
    return download_youtube(
        URL,
        tmp_path,
        "vid_x",
        settings,
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
        ydl_factory=FakeYDL,
    )


def test_success_uses_exact_options_and_returns_file(tmp_path: Path, settings: Settings) -> None:
    out = tmp_path / "vid_x.mp4"
    FakeYDL.script = [
        {"id": "dQw4w9WgXcQ", "duration": 120, "title": "Aula"},
        {
            "id": "dQw4w9WgXcQ",
            "title": "Aula",
            "write": out,
            "requested_downloads": [{"filepath": str(out)}],
        },
    ]
    (tmp_path / "vid_x.pt.vtt").write_text("WEBVTT", encoding="utf-8")
    result = run(tmp_path, settings)
    assert (result.path, result.title, result.youtube_id) == (out, "Aula", "dQw4w9WgXcQ")
    assert [p.name for p in result.subtitle_paths] == ["vid_x.pt.vtt"]
    opts = FakeYDL.instances[0].opts
    assert opts["noplaylist"] is True and opts["format"] == FORMAT
    assert opts["merge_output_format"] == "mp4" and "height<=720" in opts["format"]
    assert opts["writesubtitles"] and opts["writeautomaticsub"]
    assert opts["subtitleslangs"] == ["pt.*", "en.*"] and opts["subtitlesformat"] == "vtt"
    assert "cookiefile" not in opts  # desencorajado: só com YTDLP_COOKIES_FILE


def test_cookies_only_when_configured(tmp_path: Path, settings: Settings) -> None:
    s = settings.model_copy(update={"ytdlp_cookies_file": "/segredo/cookies.txt"})
    out = tmp_path / "vid_x.mp4"
    FakeYDL.script = [
        {"duration": 5},
        {"id": "dQw4w9WgXcQ", "write": out, "requested_downloads": [{"filepath": str(out)}]},
    ]
    run(tmp_path, s)
    assert FakeYDL.instances[0].opts["cookiefile"] == "/segredo/cookies.txt"


def test_playlist_result_is_rejected(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [{"_type": "playlist", "entries": [{}, {}]}]
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings)
    assert exc.value.code is ErrorCode.YOUTUBE_PLAYLIST_NOT_ALLOWED


def test_duration_exceeded_before_downloading(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [{"duration": settings.max_video_minutes * 60 + 1}]
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings)
    assert exc.value.code is ErrorCode.DURATION_EXCEEDED and FakeYDL.script == []


def test_live_stream_rejected(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [{"duration": None, "is_live": True}]
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings)
    assert exc.value.code is ErrorCode.DURATION_EXCEEDED


def test_match_filter_rejection_maps_to_duration_exceeded(
    tmp_path: Path, settings: Settings
) -> None:
    FakeYDL.script = [{"duration": 10}, None]  # yt-dlp devolve None quando o filtro barra
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings)
    assert exc.value.code is ErrorCode.DURATION_EXCEEDED


def test_bot_check_has_actionable_hint_and_no_retry(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [Exception("ERROR: [youtube] x: Sign in to confirm you're not a bot")]
    sleeps: list[float] = []
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings, sleeps)
    assert exc.value.code is ErrorCode.YOUTUBE_BOT_CHECK and "upload" in (exc.value.hint or "")
    assert sleeps == []


def test_js_runtime_missing_mentions_deno(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [Exception("No supported JavaScript runtime could be found")]
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings)
    assert exc.value.code is ErrorCode.YOUTUBE_JS_RUNTIME_MISSING and "Deno" in (
        exc.value.hint or ""
    )


def test_network_errors_retry_with_backoff_then_succeed(tmp_path: Path, settings: Settings) -> None:
    out = tmp_path / "vid_x.mp4"
    net = Exception("Unable to download webpage: timed out")
    FakeYDL.script = [
        net,
        net,
        {"duration": 5},
        {"id": "dQw4w9WgXcQ", "write": out, "requested_downloads": [{"filepath": str(out)}]},
    ]
    sleeps: list[float] = []
    assert run(tmp_path, settings, sleeps).path == out
    assert sleeps == list(RETRY_DELAYS_S)[:2]


def test_network_errors_give_up_after_retries(tmp_path: Path, settings: Settings) -> None:
    FakeYDL.script = [Exception("Unable to download webpage: timed out")] * 3
    sleeps: list[float] = []
    with pytest.raises(AppError) as exc:
        run(tmp_path, settings, sleeps)
    assert sleeps == list(RETRY_DELAYS_S) and exc.value.code is ErrorCode.YOUTUBE_UNAVAILABLE


def test_progress_hook_reports_fraction(tmp_path: Path, settings: Settings) -> None:
    out = tmp_path / "vid_x.mp4"
    FakeYDL.script = [
        {"duration": 5},
        {"id": "dQw4w9WgXcQ", "write": out, "requested_downloads": [{"filepath": str(out)}]},
    ]
    seen: list[float] = []
    download_youtube(
        URL,
        tmp_path,
        "vid_x",
        settings,
        on_progress=lambda f, m: seen.append(f),
        ydl_factory=FakeYDL,
    )
    hook = FakeYDL.instances[0].opts["progress_hooks"][0]
    hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 200})
    hook({"status": "finished"})
    assert seen == [0.25]
