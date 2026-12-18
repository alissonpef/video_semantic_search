"""Calibração da confiança do /identify (PRD 6.5): regressão isotônica + ECE com 10 bins.

O ajuste usa ``sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")`` (BSD-3-Clause). O
artefato pedido pelo PRD (``models/calibration/identify_isotonic.pkl``) é gravado para o
MLflow/registro, mas **a API nunca desserializa pickle**: ela lê o arquivo irmão
``identify_isotonic.json`` com os limiares da função isotônica (``X_thresholds_``,
``y_thresholds_``) e aplica a mesma interpolação linear com recorte nas pontas.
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

MIN_SAMPLES = 100  # PRD 6.5: com menos de 100 amostras, não calibrar
N_BINS = 10
PKL_NAME = "identify_isotonic.pkl"


class CropGT(BaseModel):
    """Uma linha de ``data/eval/crops_gt.jsonl`` (PRD 6.2: ``video_key, t, x, y, label_pt``)."""

    model_config = ConfigDict(extra="forbid")

    video_key: str = Field(min_length=1)
    t: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    label_pt: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)  # sinônimos aceitos como acerto


def load_crops_gt(path: Path) -> list[CropGT]:
    """Lê o JSONL (linhas vazias e ``#`` ignoradas); erro de validação cita a linha."""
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
    """``(confiança heurística, acerto)`` das identificações com 👍/👎 ainda não calibradas."""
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
    """ECE = Σ_b |B_b|/n · |acc(B_b) - conf(B_b)|, bins de largura igual em [0, 1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # conf = 1.0 vai no último bin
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
    """Ajusta a isotônica; devolve o calibrador serializável e o modelo do sklearn."""
    if len(confidences) != len(correct):
        raise ValueError("confidences e correct com tamanhos diferentes")
    if len(confidences) < min_samples:
        raise ValueError(f"{len(confidences)} amostras; mínimo {min_samples} para calibrar")
    model = _fit_sklearn(confidences, correct)
    xs = tuple(float(v) for v in model.X_thresholds_)
    ys = tuple(float(v) for v in model.y_thresholds_)
    return IsotonicCalibrator(xs, ys, len(confidences)), model


def cross_val_calibrated(
    confidences: Sequence[float], correct: Sequence[bool], *, folds: int = 5, seed: int = 0
) -> np.ndarray:
    """Confianças calibradas fora da amostra (k-fold), para um ECE "depois" honesto."""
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
    """Grava ``identify_isotonic.pkl`` (artefato do PRD) e ``identify_isotonic.json`` (runtime)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / PKL_NAME).open("wb") as fh:
        pickle.dump(model, fh)
    json_path = out_dir / JSON_NAME
    json_path.write_text(calibrator.to_json(), encoding="utf-8")
    return out_dir / PKL_NAME
