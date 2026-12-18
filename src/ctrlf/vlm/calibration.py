"""Load and apply versioned JSON confidence calibration."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
JSON_NAME = "identify_isotonic.json"
ROOT = Path(__file__).resolve().parents[3]


def default_calibration_paths() -> list[Path]:
    """Search for JSON in ``models/calibration`` do checkout (ou de ``/app``) e ``/models``."""
    return [
        ROOT / "models" / "calibration" / JSON_NAME,
        Path.cwd() / "models" / "calibration" / JSON_NAME,
        Path("/models/calibration") / JSON_NAME,
    ]


@dataclass(frozen=True)
class IsotonicCalibrator:
    x: tuple[float, ...]
    y: tuple[float, ...]
    n_samples: int = 0

    def __call__(self, confidence: float) -> float:
        value = float(np.interp(confidence, self.x, self.y))
        return min(1.0, max(0.0, value))

    def to_json(self) -> str:
        return json.dumps(
            {"kind": "isotonic", "x": list(self.x), "y": list(self.y), "n_samples": self.n_samples}
        )

    @classmethod
    def from_json(cls, text: str) -> IsotonicCalibrator:
        data = json.loads(text)
        if data.get("kind") != "isotonic" or len(data["x"]) != len(data["y"]) or not data["x"]:
            raise ValueError("arquivo de calibração inválido")
        return cls(
            tuple(map(float, data["x"])), tuple(map(float, data["y"])), int(data["n_samples"])
        )


def load_calibrator(paths: Sequence[Path] | None = None) -> IsotonicCalibrator | None:
    """Primeiro JSON válido entre ``paths``; ``None`` se não houver (``calibrated=false``)."""
    for path in paths if paths is not None else default_calibration_paths():
        if not path.is_file():
            continue
        try:
            calibrator = IsotonicCalibrator.from_json(path.read_text(encoding="utf-8"))
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("calibração ignorada (%s): %s", path, exc)
            continue
        log.info("calibração isotônica carregada de %s (%d amostras)", path, calibrator.n_samples)
        return calibrator
    return None
