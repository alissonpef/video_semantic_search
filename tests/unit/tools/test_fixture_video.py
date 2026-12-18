from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import pytest

from ctrlf.tools import make_fixture_video as mod  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return mod.make_fixture(tmp_path_factory.mktemp("fx") / "v.mp4")


def test_geometry_and_duration(video: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (
        320,
        240,
    )
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) == pytest.approx(
        12, abs=0.1
    )
    cap.release()


@pytest.mark.parametrize(("t_ms", "channel"), [(2000, 2), (6000, 0), (10000, 1)])  # BGR: R, B, G
def test_scene_background_colors(video: Path, t_ms: int, channel: int) -> None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
    ok, frame = cap.read()
    cap.release()
    assert ok
    corner = frame[5, 5]
    assert corner[channel] > 150 and sum(corner) - corner[channel] < 60


def test_no_audio_stream(video: Path) -> None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        pytest.skip("ffprobe indisponível neste ambiente")
    out = subprocess.run(  # noqa: S603
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == ""


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")
def test_fixture_is_h264_so_browsers_can_play_it(video: Path) -> None:
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    out = subprocess.run(  # noqa: S603
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "h264,yuv420p"
