"""Pipeline completo com modelos fake sobre a fixture de 3 cenas (RF-05, RNF-10)."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from ctrlf.db.repo import JobRepo, MediaRepo, VideoRepo
from ctrlf.db.repo_chapters import ChapterRepo
from ctrlf.db.repo_tracks import TrackRepo
from ctrlf.db.sqlite import connect
from ctrlf.errors import AppError
from ctrlf.pipeline import stages
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.queue.progress import InMemoryBus
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.videos import VideoStatus
from tests.integration.conftest import VIDEO, enqueue

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def test_full_pipeline_indexes_fixture(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db)
    assert execute(rt, task, db) is JobStatus.SUCCEEDED

    job = JobRepo(db).get(task.job_id)
    assert job is not None and job.status is JobStatus.SUCCEEDED and job.progress == 1.0
    assert job.stages_done == [
        Stage.DOWNLOAD, Stage.PROBE, Stage.SCENES, Stage.FRAMES,
        Stage.VISUAL_EMBED, Stage.TRANSCRIBE, Stage.SPEECH_INDEX, Stage.FINALIZE,
    ]  # fmt: skip
    video = VideoRepo(db).get(vid)
    assert video["status"] == VideoStatus.READY.value
    assert video["duration_s"] == pytest.approx(12.0, abs=0.1) and video["has_audio"] == 0
    assert Path(video["file_path"]).parent == rt.settings.videos_dir
    assert not list(rt.settings.incoming_dir.glob("*"))  # movido

    media = MediaRepo(db)
    scenes = media.scenes(vid)
    assert len(scenes) == 3
    assert scenes[1]["t_start"] == pytest.approx(4.0, abs=0.5)
    assert all(s["keyframe_id"] for s in scenes)

    frames = media.frames(vid)
    assert {f["source"] for f in frames} == {"uniform", "scene_key"}
    assert sum(f["source"] == "scene_key" for f in frames) == 3  # keyframes nunca são descartados
    # RF-09: contagem de embeddings == frames mantidos; thumbnails existem
    assert rt.store.count(rt.store.visual_name, vid) == len(frames)
    assert all((rt.settings.thumbs_dir / f["thumb_path"]).exists() for f in frames)
    assert rt.store.count(rt.store.scenes_name, vid) == 3
    # fala (FakeASR ignora a ausência de áudio) e janelas indexadas
    assert len(media.transcript(vid)) == 3
    assert len(media.speech_windows(vid)) == 1 and rt.store.count(rt.store.speech_name, vid) == 1


def test_dedup_removes_redundant_uniform_frames(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db, visual_fps=2.0)  # 24 amostras em 3 cenas de cor sólida
    execute(rt, task, db)
    frames = MediaRepo(db).frames(vid)
    # dentro de uma cena a cor não muda: só sobram os keyframes (+ o 1º frame de cada cena)
    assert len(frames) < 12 and sum(f["source"] == "scene_key" for f in frames) == 3
    assert rt.store.count(rt.store.visual_name, vid) == len(frames)
    # a cor muda de uma cena para a outra: o 1º uniform de cada cena não é redundante e fica
    for scene_idx in (0, 1, 2):
        assert any(f["source"] == "uniform" and f["scene_idx"] == scene_idx for f in frames)


def test_progress_events_for_sse_contract(rt: Runtime, db: sqlite3.Connection) -> None:
    task, _ = enqueue(rt.settings, db)
    execute(rt, task, db)
    assert isinstance(rt.bus, InMemoryBus)
    events = [e for _, e, _ in rt.bus.published]
    assert events.count("progress") >= 3 and events[-1] == "done"
    progress = [d["progress"] for _, e, d in rt.bus.published if e == "progress"]
    assert progress == sorted(progress) and progress[0] >= 0 and progress[-1] <= 1
    assert rt.bus.published[-1][2] == {
        "job_id": task.job_id,
        "status": "succeeded",
        "progress": 1.0,
    }


def test_asr_none_skips_speech_stages(rt: Runtime, db: sqlite3.Connection) -> None:
    task, vid = enqueue(rt.settings, db, asr_engine="none")
    execute(rt, task, db)
    done = JobRepo(db).get(task.job_id).stages_done  # type: ignore[union-attr]
    assert Stage.TRANSCRIBE not in done and Stage.SPEECH_INDEX not in done
    assert MediaRepo(db).transcript(vid) == []


def test_failure_marks_job_and_video_failed_and_keeps_stage(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, vid = enqueue(rt.settings, db)
    assert execute(rt, task, db, fail_at="visual_embed") is JobStatus.FAILED
    job = JobRepo(db).get(task.job_id)
    assert job is not None and job.status is JobStatus.FAILED
    assert job.error is not None and job.error.stage is Stage.VISUAL_EMBED
    assert job.error.code.value == "STAGE_FAILED" and "visual_embed" in job.error.message
    assert job.stages_done == [Stage.DOWNLOAD, Stage.PROBE, Stage.SCENES, Stage.FRAMES]
    assert VideoRepo(db).get(vid)["status"] == "failed"
    assert 0 < job.progress < 1


def test_job_resume_skips_done_stages(rt: Runtime, db: sqlite3.Connection) -> None:
    """RF-26/RNF-10: o retry retoma do estágio que falhou, sem refazer nem duplicar nada."""
    task, vid = enqueue(rt.settings, db)
    execute(rt, task, db, fail_at="visual_embed")
    jobs = JobRepo(db)
    seconds_before = dict(json.loads(jobs.get_row(task.job_id)["metrics_json"])["stage_seconds"])
    probe_mtime = Path(VideoRepo(db).get(vid)["file_path"]).stat().st_mtime_ns

    resumed = task.model_copy(update={"resume": True})
    assert execute(rt, resumed, db, fail_at="") is JobStatus.SUCCEEDED
    row = jobs.get_row(task.job_id)
    metrics = json.loads(row["metrics_json"])["stage_seconds"]
    for stage in ("download", "probe", "scenes", "frames"):
        assert metrics[stage] == seconds_before[stage]  # não foram reexecutados
    assert row["attempts"] == 2 and row["status"] == "succeeded" and row["error_code"] is None
    assert Path(VideoRepo(db).get(vid)["file_path"]).stat().st_mtime_ns == probe_mtime
    assert rt.store.count(rt.store.visual_name, vid) == len(MediaRepo(db).frames(vid))
    assert VideoRepo(db).get(vid)["status"] == "ready"


def test_resume_with_detect_and_chapters_stages_is_idempotent(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    """Integração dos estágios da Fase 2: falha em ``chapters`` → retry retoma só dele, sem
    refazer ``detect_track`` nem duplicar tracks/detecções/capítulos."""

    task, vid = enqueue(rt.settings, db)
    task = task.model_copy(
        update={"options": task.options.model_copy(update={"detect_track": True, "chapters": True})}
    )
    assert execute(rt, task, db, fail_at="chapters") is JobStatus.FAILED
    jobs = JobRepo(db)
    assert jobs.stages_done(task.job_id)[-1] is Stage.DETECT_TRACK
    tracks_before = [tuple(r) for r in TrackRepo(db).tracks(vid)]
    n_det = TrackRepo(db).count_detections(vid)
    assert tracks_before and n_det > 0
    seconds = dict(json.loads(jobs.get_row(task.job_id)["metrics_json"])["stage_seconds"])

    resumed = task.model_copy(update={"resume": True})
    assert execute(rt, resumed, db, fail_at="") is JobStatus.SUCCEEDED
    done = jobs.stages_done(task.job_id)
    assert done[-3:] == [Stage.DETECT_TRACK, Stage.CHAPTERS, Stage.FINALIZE]
    after = json.loads(jobs.get_row(task.job_id)["metrics_json"])["stage_seconds"]
    assert after["detect_track"] == seconds["detect_track"]  # não foi reexecutado
    assert [tuple(r) for r in TrackRepo(db).tracks(vid)] == tracks_before
    assert TrackRepo(db).count_detections(vid) == n_det
    chapters = ChapterRepo(db).list(vid)
    assert len(chapters) == 1 and chapters[0].source == "heuristic"
    assert VideoRepo(db).get(vid)["status"] == "ready"


def test_rerunning_everything_does_not_duplicate_rows_or_embeddings(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, vid = enqueue(rt.settings, db)
    execute(rt, task, db)
    counts = (
        len(MediaRepo(db).frames(vid)),
        len(MediaRepo(db).scenes(vid)),
        len(MediaRepo(db).transcript(vid)),
        rt.store.count(rt.store.visual_name, vid),
        rt.store.count(rt.store.speech_name, vid),
    )
    # reexecuta os estágios que não dependem do arquivo de origem (já movido)
    again = task.model_copy(update={"resume": False})
    shutil.copy2(
        VIDEO, rt.settings.incoming_dir / f"{vid}.mp4"
    ) if rt.settings.incoming_dir.exists() else None
    execute(rt, again, db)
    assert counts == (
        len(MediaRepo(db).frames(vid)),
        len(MediaRepo(db).scenes(vid)),
        len(MediaRepo(db).transcript(vid)),
        rt.store.count(rt.store.visual_name, vid),
        rt.store.count(rt.store.speech_name, vid),
    )


def test_missing_source_file_fails_with_actionable_message(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, _ = enqueue(rt.settings, db)
    Path(task.source_ref).unlink()
    assert execute(rt, task, db) is JobStatus.FAILED
    err = JobRepo(db).get(task.job_id).error  # type: ignore[union-attr]
    assert err is not None and err.stage is Stage.DOWNLOAD and "missing" in err.message


def test_non_video_file_fails_in_probe_with_unsupported_media(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, _ = enqueue(rt.settings, db)
    Path(task.source_ref).write_text("não sou um vídeo", encoding="utf-8")
    assert execute(rt, task, db) is JobStatus.FAILED
    err = JobRepo(db).get(task.job_id).error  # type: ignore[union-attr]
    assert err is not None and err.code.value == "UNSUPPORTED_MEDIA" and err.stage is Stage.PROBE


def test_duration_limit_is_enforced_in_probe(rt: Runtime, db: sqlite3.Connection) -> None:
    short = rt.settings.model_copy(update={"max_video_minutes": 0.1})  # 6 s < 12 s
    rt2 = Runtime(short, rt.store, Models(short), bus=None)
    task, _ = enqueue(short, db)
    assert execute(rt2, task, db) is JobStatus.FAILED
    err = JobRepo(db).get(task.job_id).error  # type: ignore[union-attr]
    assert err is not None and err.code.value == "DURATION_EXCEEDED"


class _DeletesVideoWhileEmbedding:
    """Embedder que simula um ``DELETE /videos/{id}`` chegando no meio do ``visual_embed``."""

    def __init__(self, inner: object, on_first_call: object) -> None:
        self._inner, self._hook, self._fired = inner, on_first_call, False

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def embed_images(self, frames):  # type: ignore[no-untyped-def]
        if not self._fired:
            self._fired = True
            self._hook()  # type: ignore[operator]
        return self._inner.embed_images(frames)  # type: ignore[attr-defined]


def test_video_deleted_during_indexing_leaves_no_orphans(
    rt: Runtime, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressão: o worker seguia gravando no Chroma depois do DELETE (hits fantasmas na busca),
    deixava miniaturas/arquivo órfãos e ``execute`` levantava ``KeyError`` (job já apagado)."""
    task, vid = enqueue(rt.settings, db)

    def delete_like_the_api() -> None:
        other = connect(rt.settings.sqlite_path)  # type: ignore[arg-type]
        try:
            rt.store.delete_video(vid)
            file_path = VideoRepo(other).get(vid)["file_path"]
            Path(file_path).unlink(missing_ok=True)
            shutil.rmtree(rt.settings.thumbs_dir / vid, ignore_errors=True)
            VideoRepo(other).delete(vid)
        finally:
            other.close()

    original = rt.models.image_embedder
    monkeypatch.setattr(
        rt.models,
        "image_embedder",
        lambda: _DeletesVideoWhileEmbedding(original(), delete_like_the_api),
    )
    assert execute(rt, task, db) is JobStatus.CANCELLED  # não levanta
    for name in (rt.store.visual_name, rt.store.scenes_name, rt.store.speech_name):
        assert rt.store.count(name, vid) == 0, name
    assert not (rt.settings.thumbs_dir / vid).exists()
    assert list(rt.settings.videos_dir.glob(f"{vid}*")) == []
    assert VideoRepo(db).get(vid) is None and JobRepo(db).get(task.job_id) is None
    assert isinstance(rt.bus, InMemoryBus)
    _, event, data = rt.bus.published[-1]
    assert event == "done" and data["job_id"] == task.job_id and data["status"] == "cancelled"


def test_video_deleted_while_queued_is_cancelled_without_raising(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    task, vid = enqueue(rt.settings, db)
    Path(task.source_ref).unlink()
    VideoRepo(db).delete(vid)
    assert execute(rt, task, db) is JobStatus.CANCELLED
    assert list(rt.settings.videos_dir.glob(f"{vid}*")) == []


@pytest.mark.parametrize(("fps", "expected"), [(0.5, 6), (2.0, 24)])
def test_task_options_visual_fps_is_honored_by_frames_stage(
    rt: Runtime, db: sqlite3.Connection, fps: float, expected: int
) -> None:
    """Regressão: o estágio frames usava Settings.visual_fps e ignorava o payload da task."""
    task, vid = enqueue(rt.settings, db, visual_fps=fps)
    execute(rt, task, db, fail_at="visual_embed")  # para antes da dedup
    assert len(MediaRepo(db).frames(vid)) == expected  # 12 s: k/fps U meio das 3 cenas


def test_failed_job_message_carries_the_actionable_hint(
    rt: Runtime, db: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`JobError` não tem `hint`; a dica do AppError não pode se perder quando o job falha."""

    def boom(_ctx: object) -> None:
        raise AppError(ErrorCode.YOUTUBE_BOT_CHECK, "Verificação anti-bot.", hint="Use o upload.")

    monkeypatch.setitem(stages.STAGE_RUNNERS, Stage.PROBE, boom)
    task, _ = enqueue(rt.settings, db)
    assert execute(rt, task, db) is JobStatus.FAILED
    job = JobRepo(db).get(task.job_id)
    assert job and job.error
    assert job.error.code is ErrorCode.YOUTUBE_BOT_CHECK
    assert job.error.message == "Verificação anti-bot. Use o upload."
