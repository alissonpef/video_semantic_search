"""Estágio ``transcribe`` com legendas do YouTube (RF-19): precedência manual > ASR > automática."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from ctrlf.asr.base import TranscriptSegment
from ctrlf.db.repo import JobRepo, MediaRepo, VideoRepo
from ctrlf.pipeline.cancel import JobCancelled
from ctrlf.pipeline.stages import (
    Models,
    Runtime,
    StageContext,
    active_stages,
    run_speech_index,
    run_transcribe,
)
from ctrlf.queue.progress import ProgressReporter
from ctrlf.schemas.jobs import Stage
from ctrlf.schemas.primitives import new_job_id, new_video_id
from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask
from ctrlf.schemas.videos import VideoSource
from tests.conftest import FIXTURES

MANUAL_PT = "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nLegenda manual em português.\n"


class CountingASR:
    requires_audio = False

    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def transcribe(
        self, path: Path, on_progress: Callable[[float], None] | None = None
    ) -> list[TranscriptSegment]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("whisper explodiu")
        return [TranscriptSegment(0.0, 2.0, "texto do asr", "pt")]

    def unload(self) -> None:
        return None


class FakeModels(Models):
    def __init__(self, rt: Runtime, asr: CountingASR) -> None:
        super().__init__(rt.settings)
        self._asr = asr

    def asr(self) -> CountingASR:  # type: ignore[override]
        return self._asr


def _ctx(  # noqa: PLR0913
    rt: Runtime,
    db: sqlite3.Connection,
    asr: CountingASR,
    *,
    source: VideoSource = VideoSource.YOUTUBE,
    captions: bool = True,
    asr_engine: str = "faster_whisper",
) -> StageContext:
    video_id, job_id = new_video_id(), new_job_id()
    rt.settings.videos_dir.mkdir(parents=True, exist_ok=True)
    video_file = rt.settings.videos_dir / f"{video_id}.mp4"
    shutil.copy2(FIXTURES / "sample_3scenes.mp4", video_file)
    VideoRepo(db).create(video_id, source=source, file_path=str(video_file))
    VideoRepo(db).update_probe(
        video_id, duration_s=12.0, fps=10.0, width=320, height=240, has_audio=True
    )
    task = IndexVideoTask(
        job_id=job_id,
        video_id=video_id,
        source=source,
        source_ref="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        options=IndexOptions(
            profile="cpu",
            visual_fps=0.5,
            asr_engine=asr_engine,  # type: ignore[arg-type]
            use_youtube_captions=captions,
            detect_track=False,
            chapters=False,
        ),
    )
    JobRepo(db).create(job_id, video_id, "index_video", task.model_dump_json())
    runtime = Runtime(rt.settings, rt.store, FakeModels(rt, asr), bus=rt.bus)
    reporter = ProgressReporter(JobRepo(db), rt.bus, job_id, video_id, active_stages(task))
    return StageContext(runtime, task, db, reporter)


def _sub(ctx: StageContext, lang: str, text: str) -> None:
    (ctx.settings.videos_dir / f"{ctx.video_id}.{lang}.vtt").write_text(text, encoding="utf-8")


def _auto(ctx: StageContext, lang: str = "pt") -> None:
    shutil.copy(FIXTURES / "sample.vtt", ctx.settings.videos_dir / f"{ctx.video_id}.{lang}.vtt")


def _sources(db: sqlite3.Connection, video_id: str) -> set[str]:
    return {r["source"] for r in MediaRepo(db).transcript(video_id)}


def test_manual_caption_skips_asr(rt: Runtime, db: sqlite3.Connection) -> None:
    asr = CountingASR()
    ctx = _ctx(rt, db, asr)
    _sub(ctx, "pt", MANUAL_PT)
    _auto(ctx, "en")
    run_transcribe(ctx)
    assert asr.calls == 0
    rows = MediaRepo(db).transcript(ctx.video_id)
    assert [(r["text"], r["source"], r["lang"]) for r in rows] == [
        ("Legenda manual em português.", "yt_manual", "pt")
    ]
    run_speech_index(ctx)  # a janela indexada carrega source=yt_manual no Chroma
    got = rt.store._col(rt.store.speech_name).get(where={"video_id": ctx.video_id})
    assert {m["source"] for m in got["metadatas"]} == {"yt_manual"}


def test_auto_caption_does_not_override_asr(rt: Runtime, db: sqlite3.Connection) -> None:
    asr = CountingASR()
    ctx = _ctx(rt, db, asr)
    _auto(ctx)
    run_transcribe(ctx)
    assert asr.calls == 1 and _sources(db, ctx.video_id) == {"asr"}


def test_auto_caption_used_when_asr_disabled(rt: Runtime, db: sqlite3.Connection) -> None:
    asr = CountingASR()
    ctx = _ctx(rt, db, asr, asr_engine="none")
    assert Stage.TRANSCRIBE in active_stages(ctx.task)  # RF-19 mantém o estágio sem ASR
    _auto(ctx)
    run_transcribe(ctx)
    assert asr.calls == 0
    rows = MediaRepo(db).transcript(ctx.video_id)
    assert {r["source"] for r in rows} == {"yt_auto"}
    assert rows[0]["text"] == "hoje vamos falar de gradiente"  # roll-up deduplicado


def test_auto_caption_used_when_asr_fails(rt: Runtime, db: sqlite3.Connection) -> None:
    asr = CountingASR(fail=True)
    ctx = _ctx(rt, db, asr)
    _auto(ctx)
    run_transcribe(ctx)
    assert asr.calls == 1 and _sources(db, ctx.video_id) == {"yt_auto"}


def test_asr_failure_without_captions_still_raises(rt: Runtime, db: sqlite3.Connection) -> None:
    ctx = _ctx(rt, db, CountingASR(fail=True))
    with pytest.raises(RuntimeError):
        run_transcribe(ctx)


def test_captions_ignored_when_option_off(rt: Runtime, db: sqlite3.Connection) -> None:
    asr = CountingASR()
    ctx = _ctx(rt, db, asr, captions=False)
    _sub(ctx, "pt", MANUAL_PT)
    run_transcribe(ctx)
    assert asr.calls == 1 and _sources(db, ctx.video_id) == {"asr"}


def test_upload_without_asr_has_no_transcribe_stage(rt: Runtime, db: sqlite3.Connection) -> None:
    ctx = _ctx(rt, db, CountingASR(), source=VideoSource.UPLOAD, asr_engine="none")
    assert Stage.TRANSCRIBE not in active_stages(ctx.task)


def test_job_cancelled_is_not_swallowed_by_auto_caption_fallback(
    rt: Runtime, db: sqlite3.Connection
) -> None:
    """Regressão: cancelar durante o ASR não pode cair no fallback de legenda automática."""

    class CancellingASR(CountingASR):
        def transcribe(
            self, path: Path, on_progress: Callable[[float], None] | None = None
        ) -> list[TranscriptSegment]:
            self.calls += 1
            raise JobCancelled("job cancelado durante transcrição")

    asr = CancellingASR()
    ctx = _ctx(rt, db, asr)
    _auto(ctx)
    with pytest.raises(JobCancelled):
        run_transcribe(ctx)
    assert asr.calls == 1
    assert MediaRepo(db).transcript(ctx.video_id) == []
