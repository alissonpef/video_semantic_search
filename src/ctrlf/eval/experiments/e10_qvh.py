"""E10 (PRD 6.3): zero-shot moment retrieval on QVHighlights ``val`` (100 queries).

Orchestrates ``ctrlf.eval.qvh``: reads annotations + qid subset, scores with SigLIP, and writes
``per_query.csv``. Records R1@0.5 / R1@0.7 only (no pass threshold).
"""

from __future__ import annotations

import csv
from pathlib import Path

from ctrlf.embed.base import ImageEmbedder, VisualTextEmbedder
from ctrlf.eval.experiments.harness import ExperimentResult, ExperimentUnavailable
from ctrlf.eval.qvh import (
    CLIP_S,
    SMOOTH_WINDOW,
    THRESHOLD_STD,
    FrameProvider,
    QVHReport,
    SiglipClipScorer,
    evaluate,
    load_annotations,
    read_ids,
)

E10_COMMAND = (
    "uv run ctrlf eval qvh --ids configs/eval/qvh/val_subset_ids.txt "
    "--annotations data/qvh/highlight_val_release.jsonl --videos-dir data/qvh/videos --mlflow"
)


def write_per_query(path: Path, report: QVHReport) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "vid", "pred_start", "pred_end", "best_iou"])
        for r in report.results:
            writer.writerow([r.qid, r.vid, r.pred[0], r.pred[1], r.best_iou])
    return path


def run_e10(  # noqa: PLR0913, PLR0917
    annotations: Path,
    ids_path: Path,
    frames: FrameProvider,
    image: ImageEmbedder,
    text: VisualTextEmbedder,
    out_dir: Path,
    *,
    model: str = "",
) -> ExperimentResult:
    if not annotations.exists():
        raise ExperimentUnavailable(f"missing QVHighlights annotations: {annotations}", E10_COMMAND)
    if not ids_path.exists():
        raise ExperimentUnavailable(f"missing qid list: {ids_path}", E10_COMMAND)
    ids = read_ids(ids_path)
    by_qid = {q.qid: q for q in load_annotations(annotations)}
    unknown = [qid for qid in ids if qid not in by_qid]
    if unknown:
        raise ExperimentUnavailable(f"qids not found in annotations file: {unknown[:10]}")
    queries = [by_qid[qid] for qid in ids]
    report = evaluate(queries, SiglipClipScorer(frames, image, text))
    if not report.results:
        raise ExperimentUnavailable(
            f"no subset videos available ({len(report.missing)} missing)", E10_COMMAND
        )
    csv_path = write_per_query(out_dir / "qvh_per_query.csv", report)
    return ExperimentResult(
        name="e10",
        params={
            "model": model,
            "clip_s": CLIP_S,
            "smoothing": f"moving_average_{SMOOTH_WINDOW}",
            "threshold": f"mean+{THRESHOLD_STD}*std",
            "n_ids": len(ids),
        },
        metrics=report.metrics,
        details={"missing_qids": report.missing},
        artifacts=[csv_path],
    )
