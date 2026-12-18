from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from ctrlf.errors import AppError
from ctrlf.video.decode import VideoReader, normalize_to_cfr, resize_to_width, save_thumbnail
from ctrlf.video.sampling import dedup_mask, select_timestamps
from ctrlf.video.scenes import SceneSpan, detect_scenes, normalize_scenes
from tests.conftest import FIXTURES

VIDEO = FIXTURES / "sample_3scenes.mp4"


# ---------- cenas ----------
def test_normalize_scenes_covers_whole_video() -> None:
    scenes = normalize_scenes([(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)], 12.0)
    assert [(s.t_start, s.t_end) for s in scenes] == [(0, 4), (4, 8), (8, 12)]
    assert [s.idx for s in scenes] == [0, 1, 2]


def test_normalize_scenes_no_cuts_is_single_scene() -> None:
    assert normalize_scenes([], 7.5) == [SceneSpan(0, 0.0, 7.5)]


def test_normalize_scenes_merges_tiny_scene_into_previous() -> None:
    scenes = normalize_scenes([(0.0, 5.0), (5.0, 5.02), (5.02, 10.0)], 10.0)
    assert [(s.t_start, s.t_end) for s in scenes] == [(0.0, 5.02), (5.02, 10.0)]


def test_normalize_scenes_ignores_out_of_range_cuts_and_stays_contiguous() -> None:
    scenes = normalize_scenes([(1.0, 5.0), (5.5, 9.0), (50.0, 60.0)], 10.0)
    assert [(s.t_start, s.t_end) for s in scenes] == [(0.0, 1.0), (1.0, 5.5), (5.5, 10.0)]
    assert all(a.t_end == b.t_start for a, b in itertools.pairwise(scenes))


def test_normalize_scenes_rejects_bad_duration() -> None:
    with pytest.raises(ValueError):
        normalize_scenes([], 0)


def test_detect_scenes_on_fixture_finds_three_scenes() -> None:
    scenes = detect_scenes(VIDEO, 12.0)
    assert len(scenes) == 3
    assert scenes[1].t_start == pytest.approx(4.0, abs=0.5)
    assert scenes[2].t_start == pytest.approx(8.0, abs=0.5)
    assert scenes[0].t_start == 0 and scenes[-1].t_end == pytest.approx(12.0)


# ---------- amostragem ----------
THREE = [SceneSpan(0, 0, 4), SceneSpan(1, 4, 8), SceneSpan(2, 8, 12)]


def test_select_timestamps_union_sorted_unique() -> None:
    samples = select_timestamps(THREE, 12.0, visual_fps=0.5)
    ts = [s.t_sec for s in samples]
    assert ts == sorted(ts) and len(ts) == len(set(ts))
    keys = [s for s in samples if s.source == "scene_key"]
    assert [k.t_sec for k in keys] == [2.0, 6.0, 10.0]  # meio de cada cena
    assert {s.t_sec for s in samples if s.source == "uniform"} >= {0.0, 4.0, 8.0}
    assert 2.0 in ts and next(s for s in samples if s.t_sec == 2.0).source == "scene_key"  # colisão


def test_select_timestamps_assigns_scene_idx_and_respects_end() -> None:
    samples = select_timestamps(THREE, 12.0, visual_fps=1.0)
    assert max(s.t_sec for s in samples) < 12.0
    for s in samples:
        scene = THREE[s.scene_idx]
        assert scene.t_start <= s.t_sec <= scene.t_end


def test_select_timestamps_uniform_density() -> None:
    one = [SceneSpan(0, 0, 10)]
    uniform = [s for s in select_timestamps(one, 10.0, visual_fps=2.0) if s.source == "uniform"]
    assert len(uniform) == 19  # 0, 0.5 ... 9.5 menos o 5.0 (ocupado pelo keyframe da cena)
    assert uniform[1].t_sec == 0.5


@pytest.mark.parametrize("fps", [0, -1])
def test_select_timestamps_validates(fps: float) -> None:
    with pytest.raises(ValueError):
        select_timestamps(THREE, 12.0, fps)
    with pytest.raises(ValueError):
        select_timestamps([], 12.0, 1.0)


def unit(*v: float) -> np.ndarray:
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def test_dedup_drops_similar_uniform_but_never_keyframes() -> None:
    embs = np.stack([unit(1, 0), unit(1, 0.01), unit(1, 0.02), unit(0, 1), unit(0, 1)])
    sources = ["uniform", "uniform", "scene_key", "uniform", "uniform"]
    assert dedup_mask(embs, sources, 0.95) == [True, False, True, True, False]  # type: ignore[arg-type]


def test_dedup_compares_against_last_kept_not_previous() -> None:
    # deriva lenta: cada passo é similar ao anterior, mas o último mantido fica para trás
    angles = np.linspace(0, 0.9, 10)
    embs = np.stack([unit(np.cos(a), np.sin(a)) for a in angles])
    mask = dedup_mask(embs, ["uniform"] * 10, 0.95)
    assert mask[0] is True and 3 <= sum(mask) < 10


def test_dedup_length_mismatch() -> None:
    with pytest.raises(ValueError):
        dedup_mask(np.zeros((2, 2), dtype=np.float32), ["uniform"], 0.9)


# ---------- decode ----------
def test_reader_seeks_to_scene_colors() -> None:
    with VideoReader(VIDEO) as reader:
        frames = {t: f for t, f in reader.frames_at([2.0, 6.0, 10.0])}
    for t, channel in ((2.0, 2), (6.0, 0), (10.0, 1)):  # BGR: vermelho, azul, verde
        corner = frames[t][5, 5]
        assert corner[channel] > 150 and int(corner.sum()) - int(corner[channel]) < 60


def test_reader_rejects_missing_file(tmp_path: Path) -> None:

    with pytest.raises(AppError):
        VideoReader(tmp_path / "nao_existe.mp4")


def test_thumbnail_is_320_wide_jpeg(tmp_path: Path) -> None:
    frame = np.full((480, 640, 3), 90, dtype=np.uint8)
    dest = tmp_path / "t" / "a.jpg"
    save_thumbnail(frame, dest)
    img = cv2.imread(str(dest))
    assert img.shape[:2] == (240, 320)
    assert dest.read_bytes()[:2] == b"\xff\xd8"
    assert resize_to_width(frame[:, :100], 320).shape[1] == 100  # sem upscaling


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg ausente")
def test_normalize_to_cfr_produces_constant_fps(tmp_path: Path) -> None:
    out = tmp_path / "cfr.mp4"
    normalize_to_cfr(VIDEO, out, 10)
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == pytest.approx(120, abs=2)
    cap.release()
