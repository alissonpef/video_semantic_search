"""Tracking with ByteTrack (``trackers.ByteTrackTracker``, Apache-2.0) and track aggregation.

``Tracker`` wraps Roboflow's ``ByteTrackTracker`` (PRD 5.10/RF-25): takes our ``Detection``
contract and returns each detection with its ``track_id`` (``None`` when ``tracker_id == -1``,
unconfirmed track excluded from aggregation). ``TrackAggregator`` summarizes each track into a
row of the ``tracks`` table (class, time span, observations, best confidence, and its timestamp).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ctrlf.detect.base import Detection

# ByteTrack measures the buffer in "frames at 30 FPS": 60 => ~2 s without detection before closing
# a track, which tolerates brief occlusions even when sampling at 2 FPS (cpu profile).
LOST_TRACK_BUFFER = 60
# Library defaults (0.7/0.6) would drop many RF-DETR-N boxes, which arrive pre-filtered by
# DETECT_CONF (0.4). 0.5 separates the two ByteTrack association stages.
TRACK_ACTIVATION_THRESHOLD = 0.5
HIGH_CONF_DET_THRESHOLD = 0.5
MINIMUM_CONSECUTIVE_FRAMES = 2
MINIMUM_IOU_THRESHOLD = 0.1


@dataclass(frozen=True)
class TrackedDetection:
    """``track_id`` is ``None`` until ByteTrack confirms the track (``tracker_id == -1``)."""

    track_id: int | None
    det: Detection


class Tracker:
    """One instance per video; call ``reset()`` at the start (PRD 5.10)."""

    def __init__(  # noqa: PLR0913
        self,
        frame_rate: float,
        *,
        lost_track_buffer: int = LOST_TRACK_BUFFER,
        track_activation_threshold: float = TRACK_ACTIVATION_THRESHOLD,
        high_conf_det_threshold: float = HIGH_CONF_DET_THRESHOLD,
        minimum_consecutive_frames: int = MINIMUM_CONSECUTIVE_FRAMES,
        minimum_iou_threshold: float = MINIMUM_IOU_THRESHOLD,
    ) -> None:
        from trackers import ByteTrackTracker  # noqa: PLC0415

        self.minimum_consecutive_frames = minimum_consecutive_frames
        self._bt = ByteTrackTracker(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            minimum_iou_threshold=minimum_iou_threshold,
            high_conf_det_threshold=high_conf_det_threshold,
        )
        self._classes: dict[str, int] = {}
        self._names: list[str] = []
        self._times: list[float] = []
        self._first_seen: dict[int, float] = {}

    def reset(self) -> None:
        self._bt.reset()
        self._times.clear()
        self._first_seen.clear()

    def _class_id(self, name: str) -> int:
        if name not in self._classes:
            self._classes[name] = len(self._names)
            self._names.append(name)
        return self._classes[name]

    def _to_sv(self, dets: Sequence[Detection]):  # type: ignore[no-untyped-def]
        import supervision as sv  # noqa: PLC0415

        if not dets:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32),
            confidence=np.array([d.conf for d in dets], dtype=np.float32),
            class_id=np.array([self._class_id(d.cls) for d in dets], dtype=int),
        )

    def update(self, dets: Sequence[Detection], t: float) -> list[TrackedDetection]:
        """Associate detections from the frame at ``t`` (seconds) with tracks.

        Returns all detections in the frame; those not yet confirmed by ByteTrack have
        ``track_id=None`` (PRD 5.10: rows with ``tracker_id == -1`` are excluded from tracks).
        ``t`` is passed as ``timestamp`` to ByteTrack, keeping the Kalman filter accurate even when
        an unreadable frame is skipped (irregular sampling).
        """
        result = self._bt.update(self._to_sv(dets), timestamp=t)
        self._times.append(t)
        if len(result) == 0:
            return []
        if not (result.confidence is not None and result.class_id is not None):
            raise ValueError("Tracker output is missing confidence or class IDs")
        tids = result.tracker_id if result.tracker_id is not None else np.full(len(result), -1)
        out: list[TrackedDetection] = []
        for xyxy, conf, cid, tid in zip(
            result.xyxy, result.confidence, result.class_id, tids, strict=True
        ):
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            det = Detection(x1, y1, x2, y2, self._names[int(cid)], float(conf))
            track_id = int(tid) if int(tid) >= 0 else None
            out.append(TrackedDetection(track_id, det))
            if track_id is not None:
                self._first_seen.setdefault(track_id, self._spawn_time())
        return out

    def _spawn_time(self) -> float:
        """Timestamp when the track was born (its 1st detection exits with ``tracker_id == -1``).

        ByteTrack counts the creating detection as the 1st update and confirms only after
        ``max(1, minimum_consecutive_frames - 1)`` consecutive associations (immature tracks that
        miss a frame are dropped), so birth is exactly that many calls earlier.
        """
        back = max(1, self.minimum_consecutive_frames - 1)
        return self._times[max(0, len(self._times) - 1 - back)]

    def spawn_times(self) -> dict[int, float]:
        """``track_id`` -> birth timestamp (for ``TrackAggregator.summaries``)."""
        return dict(self._first_seen)


@dataclass
class TrackSummary:
    track_id: int
    cls: str
    t_start: float
    t_end: float
    n_obs: int
    best_conf: float
    best_frame_t: float
    mean_conf: float


@dataclass
class _Acc:
    t_first: float
    t_last: float
    best_conf: float = -1.0
    best_t: float = 0.0
    confs: list[float] = field(default_factory=list)
    votes: Counter[str] = field(default_factory=Counter)
    conf_by_cls: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))


class TrackAggregator:
    """Accumulates confirmed observations and produces one ``TrackSummary`` per track."""

    def __init__(self) -> None:
        self._acc: dict[int, _Acc] = {}

    def add(self, t: float, tracked: Sequence[TrackedDetection]) -> None:
        for item in tracked:
            if item.track_id is None:
                continue
            acc = self._acc.setdefault(item.track_id, _Acc(t_first=t, t_last=t))
            acc.t_last = max(acc.t_last, t)
            acc.t_first = min(acc.t_first, t)
            acc.confs.append(item.det.conf)
            acc.votes[item.det.cls] += 1
            acc.conf_by_cls[item.det.cls] += item.det.conf
            if item.det.conf > acc.best_conf:
                acc.best_conf, acc.best_t = item.det.conf, t

    def summaries(self, first_seen: dict[int, float] | None = None) -> list[TrackSummary]:
        """``first_seen`` (``Tracker.spawn_times()``) pulls ``t_start`` back to track birth.

        The track class is the majority vote (tie-broken by sum of confidences): ByteTrack does
        not distinguish classes during association, so a track can receive mixed labels.
        """
        first_seen = first_seen or {}
        out = []
        for tid, acc in sorted(self._acc.items()):
            cls = max(acc.votes, key=lambda c: (acc.votes[c], acc.conf_by_cls[c]))
            t_start = min(acc.t_first, first_seen.get(tid, acc.t_first))
            out.append(
                TrackSummary(
                    track_id=tid,
                    cls=cls,
                    t_start=t_start,
                    t_end=acc.t_last,
                    n_obs=len(acc.confs),
                    best_conf=acc.best_conf,
                    best_frame_t=acc.best_t,
                    mean_conf=float(np.mean(acc.confs)),
                )
            )
        return out
