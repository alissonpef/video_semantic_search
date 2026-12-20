"""Confidence calibration for /identify (PRD 6.5): isotonic regression + 10-bin ECE.

Fitting uses ``sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")`` (BSD-3-Clause). The
artifact required by the PRD (``models/calibration/identify_isotonic.pkl``) is saved for
MLflow/registry tracking, but **the API never deserializes pickle**: it reads the sibling
``identify_isotonic.json`` file containing the isotonic function thresholds (``X_thresholds_``,
``y_thresholds_``) and applies the same linear interpolation with endpoint clipping.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sklearn.isotonic import IsotonicRegression

from ctrlf.vlm.calibration import JSON_NAME as JSON_NAME  # noqa: PLC0414
from ctrlf.vlm.calibration import IsotonicCalibrator as IsotonicCalibrator  # noqa: PLC0414
from ctrlf.vlm.calibration import load_calibrator as load_calibrator  # noqa: PLC0414

MIN_SAMPLES = 100  # PRD 6.5: do not calibrate with fewer than 100 samples
N_BINS = 10
PKL_NAME = "identify_isotonic.pkl"


class CropGT(BaseModel):
    """One line of ``data/eval/crops_gt.jsonl`` (PRD 6.2: ``video_key, t, x, y, label_pt``)."""

    model_config = ConfigDict(extra="forbid")

    video_key: str = Field(min_length=1)
    t: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    label_pt: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)  # synonyms accepted as a match


def load_crops_gt(path: Path) -> list[CropGT]:
    """Read the JSONL (blank lines and ``#`` ignored); validation errors cite the line number."""
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            rows.append(CropGT.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return rows


def feedback_pairs(rows: Sequence[Any]) -> list[tuple[float, bool]]:
    """``(heuristic confidence, correct)`` for uncalibrated identifications with thumbs up/down."""
    pairs = []
    for row in rows:
        result = json.loads(row["result_json"])
        if result.get("calibrated") or result.get("detector_class") == "person":
            continue
        pairs.append((float(result["confidence"]), row["user_feedback"] == "correct"))
    return pairs


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = N_BINS
) -> float:
    """ECE = Σ_b |B_b|/n · |acc(B_b) - conf(B_b)|, equal-width bins in [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # conf = 1.0 goes to the last bin
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.sum() / conf.size * abs(hits[mask].mean() - conf[mask].mean())
    return float(total)


def _fit_sklearn(confidences: Sequence[float], correct: Sequence[bool]) -> IsotonicRegression:
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(np.asarray(confidences, dtype=np.float64), np.asarray(correct, dtype=np.float64))
    return model


def fit_isotonic(
    confidences: Sequence[float], correct: Sequence[bool], *, min_samples: int = MIN_SAMPLES
) -> tuple[IsotonicCalibrator, object]:
    """Fit isotonic regression; return the serializable calibrator and the sklearn model."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if len(confidences) < min_samples:
        raise ValueError(f"{len(confidences)} samples; minimum {min_samples} required to calibrate")
    model = _fit_sklearn(confidences, correct)
    xs = tuple(float(v) for v in model.X_thresholds_)
    ys = tuple(float(v) for v in model.y_thresholds_)
    return IsotonicCalibrator(xs, ys, len(confidences)), model


def cross_val_calibrated(
    confidences: Sequence[float], correct: Sequence[bool], *, folds: int = 5, seed: int = 0
) -> np.ndarray:
    """Out-of-sample calibrated confidences (k-fold) for an honest 'after' ECE."""
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(conf.size)
    out = np.empty_like(conf)
    for fold in np.array_split(order, folds):
        train = np.setdiff1d(order, fold)
        model = _fit_sklearn(conf[train].tolist(), hits[train].astype(bool).tolist())
        out[fold] = model.predict(conf[fold])
    return out


def save_calibration(calibrator: IsotonicCalibrator, model: object, out_dir: Path) -> Path:
    """Write ``identify_isotonic.pkl`` (PRD artifact) and ``identify_isotonic.json`` (runtime)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / PKL_NAME).open("wb") as fh:
        pickle.dump(model, fh)
    json_path = out_dir / JSON_NAME
    json_path.write_text(calibrator.to_json(), encoding="utf-8")
    return out_dir / PKL_NAME
