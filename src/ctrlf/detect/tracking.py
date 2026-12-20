"""Tracking com ByteTrack (``trackers.ByteTrackTracker``, Apache-2.0) e agregação por track.

``Tracker`` envolve o ``ByteTrackTracker`` da Roboflow (PRD 5.10/RF-25): recebe ``Detection`` do
nosso contrato e devolve cada detecção com o ``track_id`` (``None`` quando ``tracker_id == -1``,
track ainda não confirmado, que não entra na agregação). ``TrackAggregator`` resume cada track
numa linha da tabela ``tracks`` (classe, intervalo, observações, melhor confiança e o seu instante).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ctrlf.detect.base import Detection

# O ByteTrack mede o buffer em "frames a 30 FPS": 60 => ~2 s sem detecção antes de encerrar o track,
# o que tolera oclusões curtas mesmo amostrando a 2 FPS (perfil cpu).
LOST_TRACK_BUFFER = 60
# Os defaults da biblioteca (0,7/0,6) descartariam boa parte das caixas do RF-DETR-N, que já chegam
# filtradas por DETECT_CONF (0,4). 0,5 separa as duas etapas de associação do ByteTrack.
TRACK_ACTIVATION_THRESHOLD = 0.5
HIGH_CONF_DET_THRESHOLD = 0.5
MINIMUM_CONSECUTIVE_FRAMES = 2
MINIMUM_IOU_THRESHOLD = 0.1


@dataclass(frozen=True)
class TrackedDetection:
    """``track_id`` é ``None`` enquanto o ByteTrack não confirma o track (``tracker_id == -1``)."""

    track_id: int | None
    det: Detection


class Tracker:
    """Uma instância por vídeo; ``reset()`` no início (PRD 5.10)."""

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
        """Associa as detecções do frame em ``t`` (segundos) aos tracks.

        Devolve todas as detecções do frame; as que o ByteTrack ainda não confirmou saem com
        ``track_id=None`` (PRD 5.10: linhas com ``tracker_id == -1`` não entram nos tracks).
        ``t`` vai como ``timestamp`` ao ByteTrack, o que mantém o Kalman correto mesmo quando um
        frame ilegível é pulado (amostragem irregular).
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
        """Instante em que o track nasceu (a 1ª detecção sai com ``tracker_id == -1``).

        O ByteTrack conta a detecção que cria o track como 1ª atualização e só confirma após
        ``max(1, minimum_consecutive_frames - 1)`` associações consecutivas (tracks imaturos que
        perdem um frame são removidos), então o nascimento está exatamente essas chamadas atrás.
        """
        back = max(1, self.minimum_consecutive_frames - 1)
        return self._times[max(0, len(self._times) - 1 - back)]

    def spawn_times(self) -> dict[int, float]:
        """``track_id`` -> instante de nascimento (para ``TrackAggregator.summaries``)."""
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
    """Acumula as observações confirmadas e produz um ``TrackSummary`` por track."""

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
        """``first_seen`` (``Tracker.spawn_times()``) antecipa ``t_start`` ao nascimento do track.

        A classe do track é a mais votada (desempate pela soma das confianças): o ByteTrack não
        distingue classes na associação, então um track pode receber rótulos diferentes.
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
