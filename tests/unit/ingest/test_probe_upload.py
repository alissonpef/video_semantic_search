from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from ctrlf.errors import AppError
from ctrlf.ingest.probe import _rate, parse_probe, probe
from ctrlf.ingest.upload import store_stream, suffix_of, validate_media
from ctrlf.schemas.primitives import ErrorCode
from tests.conftest import FIXTURES

VIDEO = FIXTURES / "sample_3scenes.mp4"
needs_ffprobe = pytest.mark.skipif(
    __import__("shutil").which("ffprobe") is None, reason="ffprobe ausente"
)


def test_rate_parsing() -> None:
    assert _rate("30000/1001") == pytest.approx(29.97, abs=0.01)
    assert _rate("10/1") == 10
    assert _rate("0/0") is None
    assert _rate(None) is None
    assert _rate("abc/2") is None
    assert _rate("25") == 25


def stream(**kw: object) -> dict:
    return {"codec_type": "video", "codec_name": "h264", "width": 640, "height": 360, **kw}


def test_parse_probe_basic() -> None:
    res = parse_probe(
        {
            "streams": [
                stream(avg_frame_rate="30/1", r_frame_rate="30/1"),
                {"codec_type": "audio"},
            ],
            "format": {"duration": "12.5"},
        }
    )
    assert (res.duration_s, res.fps, res.width, res.has_audio, res.is_vfr) == (
        12.5,
        30,
        640,
        True,
        False,
    )


def test_parse_probe_detects_vfr_and_falls_back_to_stream_duration() -> None:
    res = parse_probe(
        {
            "streams": [stream(avg_frame_rate="2000/101", r_frame_rate="30/1", duration="5")],
            "format": {},
        }
    )
    assert res.is_vfr is True and res.duration_s == 5.0


def test_parse_probe_ignores_cover_art_streams() -> None:
    cover = stream(disposition={"attached_pic": 1})
    with pytest.raises(AppError) as exc:
        parse_probe({"streams": [cover], "format": {"duration": "3"}})
    assert exc.value.code is ErrorCode.UNSUPPORTED_MEDIA


@pytest.mark.parametrize(
    "data",
    [
        {"streams": [{"codec_type": "audio"}], "format": {"duration": "3"}},
        {"streams": [stream()], "format": {"duration": "N/A"}},
        {"streams": [stream()], "format": {"duration": "0"}},
        {},
    ],
)
def test_parse_probe_rejects_unusable_media(data: dict) -> None:
    with pytest.raises(AppError) as exc:
        parse_probe(data)
    assert exc.value.code is ErrorCode.UNSUPPORTED_MEDIA and exc.value.status_code == 415


@needs_ffprobe
def test_probe_real_fixture() -> None:
    res = probe(VIDEO)
    assert res.duration_s == pytest.approx(12.0, abs=0.1)
    assert (res.width, res.height) == (320, 240)
    assert res.fps == pytest.approx(10) and res.has_audio is False and res.is_vfr is False


@needs_ffprobe
def test_text_file_renamed_to_mp4_is_rejected(tmp_path: Path) -> None:
    fake = tmp_path / "x.mp4"
    fake.write_text("isto não é um vídeo", encoding="utf-8")
    with pytest.raises(AppError) as exc:
        probe(fake)
    assert exc.value.code is ErrorCode.UNSUPPORTED_MEDIA


@needs_ffprobe
def test_duration_limit(tmp_path: Path) -> None:
    assert validate_media(VIDEO, max_minutes=1).duration_s == pytest.approx(12, abs=0.1)
    with pytest.raises(AppError) as exc:
        validate_media(VIDEO, max_minutes=0.1)  # 6 s < 12 s
    assert exc.value.code is ErrorCode.DURATION_EXCEEDED


@pytest.mark.parametrize("name", ["a.mp4", "A.MOV", "x.y.mkv"])
def test_allowed_suffixes(name: str) -> None:
    assert suffix_of(name) in {".mp4", ".mov", ".mkv"}


@pytest.mark.parametrize("name", ["a.txt", "video", "", None, "a.avi"])
def test_disallowed_suffixes(name: str | None) -> None:
    with pytest.raises(AppError) as exc:
        suffix_of(name)
    assert exc.value.code is ErrorCode.UNSUPPORTED_MEDIA


def test_store_stream_hashes_and_writes(tmp_path: Path) -> None:
    payload = b"abc" * 1000
    stored = store_stream(io.BytesIO(payload), tmp_path / "in", ".mp4", max_bytes=10_000)

    assert stored.sha256 == hashlib.sha256(payload).hexdigest()
    assert stored.size_bytes == 3000 and stored.path.read_bytes() == payload


def test_store_stream_enforces_limit_and_cleans_up(tmp_path: Path) -> None:
    with pytest.raises(AppError) as exc:
        store_stream(io.BytesIO(b"x" * 5000), tmp_path / "in", ".mp4", max_bytes=1000)
    assert exc.value.code is ErrorCode.FILE_TOO_LARGE and exc.value.status_code == 413
    assert list((tmp_path / "in").iterdir()) == []
