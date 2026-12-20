"""Calibração isotônica e ECE (PRD 6.5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ctrlf.eval.calibration import (
    JSON_NAME,
    PKL_NAME,
    IsotonicCalibrator,
    cross_val_calibrated,
    expected_calibration_error,
    feedback_pairs,
    fit_isotonic,
    load_calibrator,
    save_calibration,
)


def test_ece_reference_values() -> None:
    assert expected_calibration_error([], []) == 0.0
    assert expected_calibration_error([1.0, 1.0], [True, True]) == pytest.approx(0.0)
    # bin 0.9: conf 0.95, acc 0.5 → |0.5-0.95| ; bin 0.1: conf 0.15, acc 0 → 0.15 ; pesos 2/4 e 2/4
    ece = expected_calibration_error([0.95, 0.95, 0.15, 0.15], [True, False, False, False])
    assert ece == pytest.approx(0.5 * 0.45 + 0.5 * 0.15)


def overconfident(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0, 1, n)
    correct = rng.uniform(0, 1, n) < conf**2  # acerto real menor que a confiança
    return conf, correct


def test_isotonic_reduces_ece_and_roundtrips(tmp_path: Path) -> None:
    conf, correct = overconfident()
    before = expected_calibration_error(conf, correct)
    cal, model = fit_isotonic(conf.tolist(), correct.tolist())
    after = expected_calibration_error([cal(c) for c in conf], correct)
    assert after < before and before > 0.1
    # o calibrador JSON reproduz o predict do sklearn
    np.testing.assert_allclose([cal(c) for c in conf], model.predict(conf), atol=1e-9)  # type: ignore[attr-defined]
    assert all(cal(x) == cal(x) and 0 <= cal(x) <= 1 for x in (-1.0, 0.0, 2.0))
    honest = cross_val_calibrated(conf, correct)
    assert honest.shape == conf.shape and expected_calibration_error(honest, correct) < before

    save_calibration(cal, model, tmp_path)
    assert (tmp_path / PKL_NAME).is_file() and (tmp_path / JSON_NAME).is_file()
    loaded = load_calibrator([tmp_path / "ausente.json", tmp_path / JSON_NAME])
    assert loaded == cal


def test_refuses_fewer_than_100_samples() -> None:
    conf, correct = overconfident(99)
    with pytest.raises(ValueError, match="minimum 100"):
        fit_isotonic(conf.tolist(), correct.tolist())


def test_feedback_pairs_skip_calibrated_and_person() -> None:
    rows = [
        {
            "result_json": '{"confidence": 0.8, "calibrated": false, "detector_class": "cup"}',
            "user_feedback": "correct",
        },
        {
            "result_json": '{"confidence": 0.3, "calibrated": false, "detector_class": null}',
            "user_feedback": "wrong",
        },
        {
            "result_json": '{"confidence": 0.9, "calibrated": true, "detector_class": "cup"}',
            "user_feedback": "correct",
        },
        {
            "result_json": '{"confidence": 0.9, "calibrated": false, "detector_class": "person"}',
            "user_feedback": "correct",
        },
    ]
    assert feedback_pairs(rows) == [(0.8, True), (0.3, False)]


def test_load_calibrator_missing_or_invalid(tmp_path: Path) -> None:
    assert load_calibrator([tmp_path / JSON_NAME]) is None
    bad = tmp_path / JSON_NAME
    bad.write_text('{"kind": "isotonic", "x": [], "y": []}', encoding="utf-8")
    assert load_calibrator([bad]) is None
    assert IsotonicCalibrator((0.2, 0.8), (0.1, 0.9))(0.5) == pytest.approx(0.5)
