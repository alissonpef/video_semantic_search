"""Estágio detect_track com FakeDetector sobre a fixture de 12 s (RF-25, R-06)."""

from __future__ import annotations

import shutil
import sqlite3

import numpy as np
import pytest

from ctrlf.db.repo import JobRepo
from ctrlf.db.repo_tracks import TrackRepo
from ctrlf.detect.fake import FakeDetector
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stage_detect import run_detect_track, sample_frames
from ctrlf.pipeline.stages import Models, Runtime, StageContext
from ctrlf.queue.progress import ProgressReporter
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.tasks import IndexVideoTask
from tests.integration.conftest import VIDEO, enqueue

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def with_detect(task: IndexVideoTask) -> IndexVideoTask:
    return task.model_copy(
        update={"options": task.options.model_copy(update={"detect_track": True})}
    )


def context(rt: Runtime, task: IndexVideoTask, db: sqlite3.Connection) -> StageContext:
    reporter = ProgressReporter(JobRepo(db), None, task.job_id, task.video_id, [Stage.DETECT_TRACK])
    reporter.stage = Stage.DETECT_TRACK
    return StageContext(rt, task, db, reporter)


class SpyDetector(FakeDetector):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.fail, self.unloads, self.frames = fail, 0, 0

    def detect(self, frames_bgr, conf=0.0):  # type: ignore[no-untyped-def]
        if self.fail:
            raise RuntimeError("falha simulada do detector")
        self.frames += len(frames_bgr)
        return super().detect(frames_bgr, conf)

    def unload(self) -> None:
        self.unloads += 1


class SpyModels(Models):
    def __init__(self, settings, detector: SpyDetector) -> None:  # type: ignore[no-untyped-def]
        super().__init__(settings)
        self.det = detector

    def detector(self) -> SpyDetector:
        return self.det


def test_sample_frames_follows_detect_fps() -> None:
    ts = [t for t, _ in sample_frames(VIDEO, 2.0, 12.0)]
    assert len(ts) == 24
    assert np.allclose(np.diff(ts), 0.5, atol=0.05) and ts[0] == 0.0


def test_pipeline_with_detect_track_writes_one_cup_track(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, vid = enqueue(rt.settings, db)
    task = with_detect(task)
    assert execute(rt, task, db) is JobStatus.SUCCEEDED
    job = JobRepo(db).get(task.job_id)
    assert job is not None and job.stages_done[-2:] == [Stage.DETECT_TRACK, Stage.FINALIZE]

    repo = TrackRepo(db)
    (track,) = repo.tracks(vid)
    assert track["cls"] == "cup" and track["track_id"] == 0
    step = 1 / rt.settings.detect_fps  # type: ignore[operator]
    assert track["t_start"] == pytest.approx(0.0)  # cobre o vídeo todo
    assert track["t_end"] >= 12.0 - 2 * step
    assert track["n_obs"] == 23  # 24 amostras; a 1ª ainda não tem track confirmado
    assert track["best_conf"] == pytest.approx(0.9)
    assert track["t_start"] <= track["best_frame_t"] <= track["t_end"]
    assert repo.count_detections(vid) == 24
    row = db.execute("SELECT * FROM detections WHERE video_id=? AND track_id=0", (vid,)).fetchone()
    assert (row["x1"], row["y1"], row["x2"], row["y2"]) == pytest.approx((0.3, 0.3, 0.7, 0.7))


def test_detect_track_is_idempotent_and_unloads(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db)
    execute(rt, task, db)
    spy = SpyDetector()
    rt.models = SpyModels(rt.settings, spy)
    ctx = context(rt, with_detect(task), db)
    run_detect_track(ctx)
    run_detect_track(ctx)
    assert len(TrackRepo(db).tracks(vid)) == 1 and TrackRepo(db).count_detections(vid) == 24
    assert spy.unloads == 2 and spy.frames == 48


def test_detect_track_unloads_detector_on_failure(rt: Runtime, db: sqlite3.Connection) -> None:
    task, _ = enqueue(rt.settings, db)
    execute(rt, task, db)
    spy = SpyDetector(fail=True)
    rt.models = SpyModels(rt.settings, spy)
    with pytest.raises(RuntimeError):
        run_detect_track(context(rt, with_detect(task), db))
    assert spy.unloads == 1


def test_tracks_are_removed_with_the_video(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db)
    execute(rt, with_detect(task), db)
    assert TrackRepo(db).tracks(vid)
    db.execute("DELETE FROM videos WHERE id=?", (vid,))
    db.commit()
    assert TrackRepo(db).tracks(vid) == [] and TrackRepo(db).count_detections(vid) == 0
