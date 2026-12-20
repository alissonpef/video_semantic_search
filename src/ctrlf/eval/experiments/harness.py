"""Infra comum dos experimentos: resultado, JSON em ``eval/results/`` e MLflow (opcional)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# Experimentos do MLflow (PRD 6.7); E7 não tem linha na tabela, usa "asr-eval".
MLFLOW_EXPERIMENTS = {
    "e4": "search-eval",
    "e5": "search-eval",
    "e6": "onnx-parity",
    "e7": "asr-eval",
    "e8": "search-eval",
    "e9": "identify-eval",
    "e10": "qvh-eval",
}


class ExperimentUnavailable(RuntimeError):
    """O experimento depende de algo que só o usuário tem (dados, GPU, serviço). Exit 2."""

    def __init__(self, reason: str, command: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.command = command

    def __str__(self) -> str:
        if self.command:
            return f"{self.reason}\ncomando (PENDENTE usuário): {self.command}"
        return self.reason


@dataclass
class ExperimentResult:
    name: str  # "e4", "e5", ...
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)  # aninhado: variante -> métrica
    details: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)

    @property
    def mlflow_experiment(self) -> str:
        return MLFLOW_EXPERIMENTS.get(self.name, "experiments")

    def as_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.name,
            "mlflow_experiment": self.mlflow_experiment,
            "params": self.params,
            "metrics": self.metrics,
            "details": self.details,
            "artifacts": [str(p) for p in self.artifacts],
        }


def flatten(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """``{"a": {"recall@5": 1}}`` -> ``{"a.recall_at_5": 1.0}``.

    Só números (bool vira 0/1); o MLflow não aceita ``@`` em nomes de métrica.
    """
    out: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}".replace("@", "_at_")
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{name}."))
        elif isinstance(value, int | float):  # bool é subclasse de int
            out[name] = float(value)
    return out


def write_result(result: ExperimentResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.name}.json"
    path.write_text(json.dumps(result.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def log_mlflow(result: ExperimentResult, json_path: Path | None = None) -> None:
    """Registra params/métricas/artefatos. Import tardio: o MLflow é opcional (``--mlflow``)."""
    import mlflow  # noqa: PLC0415

    mlflow.set_experiment(result.mlflow_experiment)
    with mlflow.start_run(run_name=f"{result.name}-{int(time.time())}"):
        mlflow.log_params({k: str(v)[:500] for k, v in result.params.items()})
        mlflow.log_metrics(flatten(result.metrics))
        for path in [*result.artifacts, *([json_path] if json_path else [])]:
            if path.exists():
                mlflow.log_artifact(str(path))
