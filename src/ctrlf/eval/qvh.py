"""Zero-shot moment retrieval on QVHighlights (PRD 6.2, experiment E10).

Definition (PRD 6.2): SigLIP scores per 2 s clip (center frame), smoothed with a 3-clip moving
average; threshold = ``mean + 0.5·std``; the predicted window is the contiguous segment above the
threshold containing the argmax. Metric: R1@IoU=θ, θ ∈ {0.5, 0.7}, with no pass threshold.

The core (``moving_average``, ``predict_window``, ``evaluate``) is pure; video reading sits
behind an injectable ``FrameProvider``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ctrlf.embed.base import ImageEmbedder, VisualTextEmbedder
from ctrlf.eval.metrics import r1_at_iou, temporal_iou

log = logging.getLogger(__name__)

CLIP_S = 2.0
SMOOTH_WINDOW = 3
THRESHOLD_STD = 0.5
THETAS = (0.5, 0.7)
SUBSET_SIZE = 100

Window = tuple[float, float]


@dataclass(frozen=True)
class QVHQuery:
    qid: int
    query: str
    vid: str  # {youtube_id}_{start}_{end}
    duration: float
    windows: tuple[Window, ...]


def parse_annotation(row: dict) -> QVHQuery:  # type: ignore[type-arg]
    windows = tuple((float(s), float(e)) for s, e in row.get("relevant_windows") or [])
    return QVHQuery(
        qid=int(row["qid"]),
        query=str(row["query"]),
        vid=str(row["vid"]),
        duration=float(row["duration"]),
        windows=windows,
    )


def load_annotations(path: Path) -> list[QVHQuery]:
    """Read the official JSONL (``highlight_val_release.jsonl``)."""
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(parse_annotation(json.loads(line)))
    return out


def read_ids(path: Path) -> list[int]:
    """One ``qid`` per line; blank lines and comments (``#``) are ignored."""
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if cleaned:
            ids.append(int(cleaned))
    return ids


def subset_key(qid: int) -> str:
    return hashlib.sha256(str(qid).encode()).hexdigest()


def make_subset(queries: Sequence[QVHQuery], n: int = SUBSET_SIZE) -> list[int]:
    """Deterministic subset: the ``n`` qids with GT having the smallest ``sha256(str(qid))``."""
    with_gt = [q.qid for q in queries if q.windows]
    return sorted(with_gt, key=subset_key)[:n]


def clip_centers(duration: float, clip_s: float = CLIP_S) -> list[float]:
    """Center of each clip ``[i·clip_s, min((i+1)·clip_s, duration))``."""
    if duration <= 0:
        raise ValueError("duration must be positive")
    n = math.ceil(duration / clip_s - 1e-9)
    return [(i * clip_s + min((i + 1) * clip_s, duration)) / 2.0 for i in range(n)]


def moving_average(scores: Sequence[float], window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Centered moving average; at boundaries, averages only available neighbors."""
    x = np.asarray(scores, dtype=np.float64)
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be odd and positive")
    if x.size == 0:
        return x
    kernel = np.ones(window)
    sums = np.convolve(x, kernel, mode="same")
    counts = np.convolve(np.ones_like(x), kernel, mode="same")
    return sums / counts


def predict_window(
    scores: Sequence[float],
    *,
    clip_s: float = CLIP_S,
    duration: float | None = None,
    smooth: int = SMOOTH_WINDOW,
    k_std: float = THRESHOLD_STD,
) -> Window:
    """Top-1 window (seconds) from per-clip scores (PRD 6.2).

    The contiguous segment with smoothed score ``>= mean + k·std`` containing the argmax. If the
    argmax itself falls below the threshold (possible with very concentrated distributions), the
    window is just the argmax clip.
    """
    s = moving_average(scores, smooth)
    if s.size == 0:
        raise ValueError("no scores")
    threshold = float(s.mean() + k_std * s.std())
    best = int(np.argmax(s))
    lo = hi = best
    if s[best] >= threshold:
        while lo > 0 and s[lo - 1] >= threshold:
            lo -= 1
        while hi < s.size - 1 and s[hi + 1] >= threshold:
            hi += 1
    end = (hi + 1) * clip_s
    if duration is not None:
        end = min(end, duration)
    return (lo * clip_s, end)


class FrameProvider(Protocol):
    def frames(self, vid: str, times: Sequence[float]) -> list[np.ndarray | None]:
        """RGB ``uint8`` frames (H, W, 3) at requested timestamps (``None`` = unreadable).

        Raises ``FileNotFoundError`` if the video is unavailable.
        """
        ...


class LocalVideoFrames:
    """Reads ``{videos_dir}/{vid}.mp4`` (QVHighlights video package naming convention)."""

    def __init__(self, videos_dir: Path) -> None:
        self.videos_dir = videos_dir

    def path(self, vid: str) -> Path:
        return self.videos_dir / f"{vid}.mp4"

    def frames(self, vid: str, times: Sequence[float]) -> list[np.ndarray | None]:
        from ctrlf.video.decode import VideoReader, bgr_to_rgb  # noqa: PLC0415

        path = self.path(vid)
        if not path.exists():
            raise FileNotFoundError(path)
        with VideoReader(path) as reader:
            return [None if f is None else bgr_to_rgb(f) for _, f in reader.frames_at(times)]


ClipScorer = Callable[[QVHQuery], np.ndarray]


class SiglipClipScorer:
    """Cosine similarity between the query and each clip's center frame; video embeddings cached."""

    def __init__(
        self,
        frames: FrameProvider,
        image: ImageEmbedder,
        text: VisualTextEmbedder,
        clip_s: float = CLIP_S,
    ) -> None:
        self.frames, self.image, self.text, self.clip_s = frames, image, text, clip_s
        self._cache: dict[str, np.ndarray] = {}

    def _video_embeddings(self, q: QVHQuery) -> np.ndarray:
        if q.vid not in self._cache:
            centers = clip_centers(q.duration, self.clip_s)
            frames = self.frames.frames(q.vid, centers)
            valid = [(i, frame) for i, frame in enumerate(frames) if frame is not None]
            if not valid:
                raise FileNotFoundError(f"no readable frame in {q.vid}")
            embs = np.full((len(frames), self.image.dim), np.nan, dtype=np.float32)
            embs[[i for i, _ in valid]] = self.image.embed_images([frame for _, frame in valid])
            self._cache[q.vid] = embs
        return self._cache[q.vid]

    def __call__(self, q: QVHQuery) -> np.ndarray:
        embs = self._video_embeddings(q)
        text = self.text.embed_text([q.query])[0]
        scores = embs @ text
        # unreadable frames receive the lowest observed score (do not skew the window)
        return np.asarray(np.where(np.isnan(scores), np.nanmin(scores), scores))


@dataclass
class QVHResult:
    qid: int
    vid: str
    pred: Window
    best_iou: float


@dataclass
class QVHReport:
    results: list[QVHResult] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)  # qids without an available video
    metrics: dict[str, float] = field(default_factory=dict)


def evaluate(  # noqa: PLR0913
    queries: Sequence[QVHQuery],
    scorer: ClipScorer,
    *,
    clip_s: float = CLIP_S,
    smooth: int = SMOOTH_WINDOW,
    k_std: float = THRESHOLD_STD,
    thetas: Sequence[float] = THETAS,
) -> QVHReport:
    """R1@IoU for each θ over queries with an available video (others go to ``missing``)."""
    report = QVHReport()
    gts: list[Sequence[Window]] = []
    for q in queries:
        try:
            scores = scorer(q)
        except FileNotFoundError as exc:
            log.warning("qid %s missing video: %s", q.qid, exc)
            report.missing.append(q.qid)
            continue
        pred = predict_window(
            list(scores), clip_s=clip_s, duration=q.duration, smooth=smooth, k_std=k_std
        )
        best = max((temporal_iou(pred, gt) for gt in q.windows), default=0.0)
        report.results.append(QVHResult(q.qid, q.vid, pred, round(best, 4)))
        gts.append(q.windows)
    preds = [r.pred for r in report.results]
    for theta in thetas:
        report.metrics[f"r1@{theta}"] = round(r1_at_iou(preds, gts, theta), 4) if preds else 0.0
    report.metrics["n"] = float(len(report.results))
    report.metrics["n_missing"] = float(len(report.missing))
    return report
