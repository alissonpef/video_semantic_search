from __future__ import annotations

import sqlite3

import pytest

from ctrlf.asr.base import TranscriptSegment
from ctrlf.asr.chunking import chunk_segments
from ctrlf.db.repo import JobRepo, VideoRepo
from ctrlf.queue.progress import InMemoryBus, ProgressReporter
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.schemas.videos import VideoSource


def seg(a: float, b: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(a, b, text)


# ---------- chunking (RF-11) ----------
def test_chunking_groups_up_to_30s_with_one_segment_overlap() -> None:
    segs = [seg(i * 10, i * 10 + 9, f"s{i}") for i in range(6)]  # 0-9, 10-19, ..., 50-59
    windows = chunk_segments(segs)
    assert [(w.t_start, w.t_end) for w in windows] == [(0, 29), (20, 49), (40, 59)]
    assert windows[0].text == "s0 s1 s2" and windows[1].text.startswith("s2")  # sobreposição
    assert [w.idx for w in windows] == [0, 1, 2]
    assert all(w.t_end - w.t_start <= 30 for w in windows)


def test_chunking_short_transcript_is_one_window() -> None:
    (w,) = chunk_segments([seg(0, 3, "a"), seg(4, 7, "b"), seg(8, 11, "c")])
    assert (w.t_start, w.t_end, w.text) == (0, 11, "a b c")


def test_chunking_oversized_segment_gets_its_own_window_and_always_advances() -> None:
    windows = chunk_segments([seg(0, 100, "longo"), seg(100, 105, "curto")])
    assert [w.text for w in windows] == ["longo", "curto"]
    assert len(windows) == 2


def test_chunking_empty_and_blank_inputs() -> None:
    assert chunk_segments([]) == []
    assert chunk_segments([seg(0, 1, "   ")]) == []


def test_chunking_sorts_unordered_segments() -> None:
    (w,) = chunk_segments([seg(5, 6, "b"), seg(0, 1, "a")])
    assert w.text == "a b"


# ---------- reporter ----------
class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def setup(db: sqlite3.Connection):  # type: ignore[no-untyped-def]
    VideoRepo(db).create("vid_a", source=VideoSource.UPLOAD, sha256="a" * 64)
    jobs = JobRepo(db)
    jobs.create("job_1", "vid_a", "index_video", "{}")
    return jobs, InMemoryBus(), Clock()


def make(setup, active=(Stage.DOWNLOAD, Stage.PROBE)):  # type: ignore[no-untyped-def]
    jobs, bus, clock = setup
    return ProgressReporter(jobs, bus, "job_1", "vid_a", active, clock=clock), jobs, bus, clock


def test_stage_transitions_always_publish(setup) -> None:  # type: ignore[no-untyped-def]
    rep, jobs, bus, _ = make(setup)
    rep.begin_stage(Stage.DOWNLOAD)
    rep.end_stage(Stage.DOWNLOAD, 0.5)
    rep.begin_stage(Stage.PROBE)
    assert [e for _, e, _ in bus.published] == ["progress"] * 3
    assert bus.published[1][2]["progress"] == pytest.approx(0.10 / 0.12, abs=1e-3)
    assert jobs.get("job_1").stages_done == [Stage.DOWNLOAD]  # type: ignore[union-attr]


def test_updates_are_throttled_to_two_per_second(setup) -> None:  # type: ignore[no-untyped-def]
    rep, jobs, bus, clock = make(setup)
    rep.begin_stage(Stage.DOWNLOAD)
    before = len(bus.published)
    for i in range(100):  # 100 updates em 1 s simulado
        clock.t += 0.01
        rep.update(i / 100, f"{i}/100")
    emitted = len(bus.published) - before
    assert 1 <= emitted <= 2
    clock.t += 1.0
    rep.update(0.99, "x")
    assert len(bus.published) - before == emitted + 1
    assert jobs.get("job_1").message == "x"  # type: ignore[union-attr]


def test_throttled_updates_are_not_written_to_sqlite(setup) -> None:  # type: ignore[no-untyped-def]
    rep, jobs, _, clock = make(setup)
    rep.begin_stage(Stage.DOWNLOAD)
    clock.t += 0.1
    rep.update(0.5, "suprimido")
    assert jobs.get("job_1").message == "download"  # type: ignore[union-attr]


def test_done_event_and_progress_clamp(setup) -> None:  # type: ignore[no-untyped-def]
    rep, _, bus, _ = make(setup)
    rep.begin_stage(Stage.DOWNLOAD)
    rep.update(5.0)  # clampado
    rep.finish(JobStatus.SUCCEEDED)
    job_id, event, data = bus.published[-1]
    assert (job_id, event, data["status"], data["progress"]) == ("job_1", "done", "succeeded", 1.0)


def test_bus_subscription_receives_events_and_unsubscribes() -> None:
    bus = InMemoryBus()
    sub = bus.subscribe("j")
    bus.publish("j", "progress", {"x": 1})
    assert sub.get(0.1) == ("progress", {"x": 1})
    assert sub.get(0.01) is None
    sub.close()
    bus.publish("j", "progress", {"x": 2})
    assert sub.get(0.01) is None


def test_eta_is_recorded_after_some_progress(setup) -> None:  # type: ignore[no-untyped-def]
    rep, jobs, _, clock = make(setup, active=(Stage.DOWNLOAD,))
    rep.begin_stage(Stage.DOWNLOAD)
    clock.t += 10
    rep.update(0.5)
    assert jobs.get("job_1").eta_seconds == pytest.approx(10.0, abs=0.5)  # type: ignore[union-attr]
