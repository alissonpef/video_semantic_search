"""ByteTrack (``trackers.ByteTrackTracker``) com detecções sintéticas e agregação (RF-25)."""

from __future__ import annotations

import pytest

from ctrlf.detect.base import Detection
from ctrlf.detect.tracking import TrackAggregator, TrackedDetection, Tracker

FPS = 2.0


def box(x: float, y: float = 100.0, cls: str = "car", conf: float = 0.9, size: float = 80.0):
    return Detection(x, y, x + size, y + size, cls, conf)


def run(frames: list[list[Detection]], tracker: Tracker | None = None):  # type: ignore[no-untyped-def]
    tracker = tracker or Tracker(frame_rate=FPS)
    agg = TrackAggregator()
    out = []
    for i, dets in enumerate(frames):
        t = i / FPS
        tracked = tracker.update(dets, t)
        agg.add(t, tracked)
        out.append(tracked)
    return tracker, agg, out


def test_object_crossing_frames_keeps_the_same_track_id() -> None:
    frames = [[box(50 + 12 * i)] for i in range(12)]  # carro andando para a direita
    tracker, agg, out = run(frames)
    ids = {d.track_id for frame in out for d in frame if d.track_id is not None}
    assert len(ids) == 1
    assert out[0][0].track_id is None  # 1ª detecção: track ainda não confirmado (tracker_id -1)
    assert all(frame[0].track_id is not None for frame in out[1:])
    (summary,) = agg.summaries(tracker.spawn_times())
    assert summary.cls == "car"
    assert summary.t_start == pytest.approx(0.0)  # nascimento do track, não a confirmação
    assert summary.t_end == pytest.approx(11 / FPS)


def test_two_distinct_objects_get_distinct_track_ids() -> None:
    frames = [[box(40 + 5 * i, cls="car"), box(600 - 5 * i, y=400, cls="person")] for i in range(8)]
    tracker, agg, out = run(frames)
    last = {d.det.cls: d.track_id for d in out[-1]}
    assert last["car"] is not None and last["person"] is not None
    assert last["car"] != last["person"]
    summaries = agg.summaries(tracker.spawn_times())
    assert sorted(s.cls for s in summaries) == ["car", "person"]


def test_object_reappearing_far_away_after_long_gap_gets_new_id() -> None:
    frames = [[box(50)] for _ in range(4)] + [[] for _ in range(10)] + [[box(900, y=500)]] * 4
    _, agg, _ = run(frames)
    assert len(agg.summaries()) == 2


def test_reset_restarts_ids_between_videos() -> None:
    tracker, _, first = run([[box(50 + 10 * i)] for i in range(4)])
    tracker.reset()
    _, _, second = run([[box(300 + 10 * i)] for i in range(4)], tracker)
    assert first[-1][0].track_id == second[-1][0].track_id == 0
    assert tracker.spawn_times() == {0: 0.0}


def test_empty_frames_are_fine() -> None:
    tracker, agg, out = run([[], [], []])
    assert out == [[], [], []] and agg.summaries(tracker.spawn_times()) == []


def test_aggregator_majority_class_best_frame_and_counts() -> None:
    agg = TrackAggregator()
    agg.add(1.0, [TrackedDetection(7, box(0, cls="car", conf=0.6))])
    agg.add(1.5, [TrackedDetection(7, box(0, cls="truck", conf=0.95))])
    agg.add(2.0, [TrackedDetection(7, box(0, cls="car", conf=0.7))])
    agg.add(2.5, [TrackedDetection(None, box(0, cls="bus", conf=0.99))])  # não confirmado: ignora
    (s,) = agg.summaries({7: 0.5})
    assert (s.track_id, s.cls, s.n_obs) == (7, "car", 3)
    assert (s.t_start, s.t_end) == (0.5, 2.0)
    assert s.best_conf == pytest.approx(0.95) and s.best_frame_t == 1.5
    assert s.mean_conf == pytest.approx((0.6 + 0.95 + 0.7) / 3)
