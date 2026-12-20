from __future__ import annotations

import sqlite3

import pytest

from ctrlf.db.repo import (
    FrameRow,
    JobRepo,
    MediaRepo,
    SceneRow,
    VideoRepo,
    global_progress,
)
from ctrlf.schemas.jobs import JobError, JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode, frame_id, new_job_id, new_video_id, scene_id, seg_id
from ctrlf.schemas.videos import VideoSource, VideoStatus


def make_video(db: sqlite3.Connection, vid: str = "vid_a", **kw: object) -> VideoRepo:
    repo = VideoRepo(db)
    repo.create(vid, source=VideoSource.UPLOAD, sha256=kw.pop("sha256", "a" * 64), **kw)  # type: ignore[arg-type]
    return repo


def test_id_formats() -> None:
    assert new_video_id().startswith("vid_") and len(new_video_id()) == 16
    assert new_job_id().startswith("job_") and len(new_job_id()) == 16
    assert frame_id("vid_a", 1.5) == "vid_a_f000001500"
    assert scene_id("vid_a", 3) == "vid_a_s0003"
    assert seg_id("vid_a", 12) == "vid_a_w00012"
    assert frame_id("vid_a", 4.0) == frame_id("vid_a", 4.0)


def test_video_roundtrip_and_counts(db: sqlite3.Connection) -> None:
    repo = make_video(db, title="aula", license="own", cloud_vlm_allowed=True)
    repo.update_probe("vid_a", duration_s=12.0, fps=10.0, width=320, height=240, has_audio=False)
    MediaRepo(db).replace_scenes("vid_a", [SceneRow(0, 0, 4), SceneRow(1, 4, 8)])
    out = repo.to_out(repo.get("vid_a"))  # type: ignore[arg-type]
    assert (out.title, out.license, out.cloud_vlm_allowed, out.has_audio) == (
        "aula",
        "own",
        True,
        False,
    )
    assert out.n_scenes == 2 and out.n_frames == 0
    assert out.stream_url == "/videos/vid_a/stream"
    assert out.status is VideoStatus.PENDING


def test_dedup_lookup_and_unique_sha(db: sqlite3.Connection) -> None:
    repo = make_video(db)
    assert repo.get_by_sha256("a" * 64)["id"] == "vid_a"  # type: ignore[index]
    assert repo.get_by_sha256("b" * 64) is None
    with pytest.raises(sqlite3.IntegrityError):
        make_video(db, "vid_b")


def test_update_fields_rejects_unknown_columns(db: sqlite3.Connection) -> None:
    repo = make_video(db)
    repo.update_fields("vid_a", title="novo")
    assert repo.get("vid_a")["title"] == "novo"  # type: ignore[index]
    with pytest.raises(ValueError):
        repo.update_fields("vid_a", status="ready; DROP TABLE videos")


def test_list_filters_by_status_and_delete_cascades(db: sqlite3.Connection) -> None:
    repo = make_video(db)
    make_video(db, "vid_b", sha256="b" * 64)
    repo.set_status("vid_a", VideoStatus.READY)
    assert [r["id"] for r in repo.list(VideoStatus.READY)] == ["vid_a"]
    assert len(repo.list()) == 2
    MediaRepo(db).replace_scenes("vid_a", [SceneRow(0, 0, 4)])
    assert repo.delete("vid_a") is True
    assert repo.delete("vid_a") is False
    assert MediaRepo(db).scenes("vid_a") == []


def test_job_lifecycle(db: sqlite3.Connection) -> None:
    make_video(db)
    jobs = JobRepo(db)
    jobs.create("job_1", "vid_a", "index_video", "{}")
    assert jobs.get("job_1").status is JobStatus.QUEUED  # type: ignore[union-attr]
    jobs.start("job_1")
    jobs.set_progress(
        "job_1", stage=Stage.FRAMES, stage_progress=0.5, progress=0.2, message="frames 1/2"
    )
    jobs.mark_stage_done("job_1", Stage.PROBE, 0.12345)
    jobs.mark_stage_done("job_1", Stage.PROBE, 0.2)  # idempotente
    job = jobs.get("job_1")
    assert job is not None
    assert (
        job.status is JobStatus.RUNNING
        and job.stage is Stage.FRAMES
        and job.message == "frames 1/2"
    )
    assert job.stages_done == [Stage.PROBE]
    assert jobs.get_row("job_1")["attempts"] == 1  # type: ignore[index]
    jobs.finish("job_1", JobStatus.SUCCEEDED)
    done = jobs.get("job_1")
    assert done is not None and done.progress == 1.0 and done.finished_at is not None


def test_job_failure_keeps_stage_and_error(db: sqlite3.Connection) -> None:
    make_video(db)
    jobs = JobRepo(db)
    jobs.create("job_1", "vid_a", "index_video", "{}")
    jobs.start("job_1")
    jobs.set_progress("job_1", stage=Stage.SCENES, stage_progress=0.3, progress=0.1, message=None)
    jobs.finish(
        "job_1", JobStatus.FAILED, error=JobError(code=ErrorCode.STAGE_FAILED, message="boom")
    )
    job = jobs.get("job_1")
    assert job is not None and job.error is not None
    assert (job.status, job.stage, job.error.code) == (
        JobStatus.FAILED,
        Stage.SCENES,
        ErrorCode.STAGE_FAILED,
    )
    jobs.start("job_1")  # retry limpa o erro e incrementa tentativas
    again = jobs.get("job_1")
    assert again is not None and again.error is None and jobs.get_row("job_1")["attempts"] == 2  # type: ignore[index]


def test_progress_values_are_clamped(db: sqlite3.Connection) -> None:
    make_video(db)
    jobs = JobRepo(db)
    jobs.create("job_1", "vid_a", "index_video", "{}")
    jobs.set_progress("job_1", stage=None, stage_progress=1.7, progress=-0.2, message=None)
    job = jobs.get("job_1")
    assert job is not None and (job.stage_progress, job.progress) == (1.0, 0.0)


def test_global_progress_renormalizes_weights() -> None:
    active = [Stage.DOWNLOAD, Stage.PROBE, Stage.FINALIZE]
    assert global_progress(active, [], None, 0) == 0
    total = 0.10 + 0.02 + 0.01
    assert global_progress(active, [Stage.DOWNLOAD], Stage.PROBE, 0.5) == pytest.approx(
        (0.10 + 0.01) / total
    )
    assert global_progress(active, active, None, 0) == pytest.approx(1.0)
    assert global_progress([], [], None, 0) == 0


def test_media_replacements_are_idempotent(db: sqlite3.Connection) -> None:
    make_video(db)
    media = MediaRepo(db)
    frames = [FrameRow(frame_id("vid_a", t), t, 0, "uniform", f"t{t}.jpg") for t in (0.0, 2.0)]
    media.replace_frames("vid_a", frames)
    media.replace_frames("vid_a", frames)
    assert len(media.frames("vid_a")) == 2
    assert media.nearest_frame("vid_a", 1.8)["t_sec"] == 2.0  # type: ignore[index]
    media.mark_frames_embedded([frames[0].id])
    assert media.get_frame(frames[0].id)["embedded"] == 1  # type: ignore[index]
    media.replace_transcript(
        "vid_a", [{"t_start": 0, "t_end": 2, "text": "olá", "lang": "pt"}], "asr"
    )
    media.replace_transcript(
        "vid_a", [{"t_start": 0, "t_end": 2, "text": "olá", "lang": "pt"}], "asr"
    )
    assert len(media.transcript("vid_a")) == 1
    media.replace_speech_windows(
        "vid_a", [{"id": "vid_a_w00000", "t_start": 0, "t_end": 2, "text": "olá"}]
    )
    assert media.speech_window("vid_a_w00000")["text"] == "olá"  # type: ignore[index]
