"""Perfil GPU (2.6): override do compose, Dockerfile do worker GPU e medição de VRAM.

O build da imagem GPU não roda no CI (sem GPU/Docker): aqui só a análise estática do contrato.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest
import torch
import yaml

from ctrlf.bench import metrics as bench
from ctrlf.config import Settings
from tests.conftest import ROOT

GPU_DOCKERFILE = ROOT / "docker" / "worker.gpu.Dockerfile"


def load(name: str) -> dict:
    return yaml.safe_load(
        (ROOT / ("docker" if name.startswith("compose.") else "") / name).read_text(
            encoding="utf-8"
        )
    )


def test_gpu_override_touches_only_the_worker_and_reserves_one_nvidia_gpu() -> None:
    override = load("compose.gpu.yaml")["services"]
    assert set(override) == {"worker"}  # a API fica sempre em CPU (PRD 5.1)
    worker = override["worker"]
    (device,) = worker["deploy"]["resources"]["reservations"]["devices"]
    assert device == {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}
    assert worker["environment"]["CTRLF_PROFILE"] == "gpu"
    # pesos do RF-DETR no volume ./models montado em /models pelo compose base
    base_volumes = load("compose.yaml")["services"]["worker"]["volumes"]
    assert "../models:/models" in base_volumes
    assert worker["environment"]["RF_HOME"].startswith("/models/")


def test_gpu_dockerfile_contract() -> None:
    text = GPU_DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(
        r"^FROM nvidia/cuda:12\.\d+\.\d+-cudnn-runtime-ubuntu22\.04@sha256:[a-f0-9]{64} AS base$",
        text,
        re.M,
    )
    assert "uv python install 3.12" in text and "--python 3.12" in text
    assert "ffmpeg" in text and "deno" in text.lower()
    version = re.search(r"DENO_VERSION=(\d+)\.(\d+)", text)
    assert version and (int(version[1]), int(version[2])) >= (2, 3)
    assert "TORCH_BACKEND=default sh /tmp/install_deps.sh" in text  # lock exato (D-ADR-05)
    assert "COPY pyproject.toml uv.lock" in text
    worker_cmd = load("compose.yaml")["services"]["worker"]["command"]
    assert f"CMD {json.dumps(worker_cmd)}" in text


def test_gpu_profile_defaults() -> None:
    s = Settings(_env_file=None, ctrlf_profile="gpu")
    assert s.detect_fps == 5.0 and s.visual_fps == 1.0
    assert Settings(_env_file=None).detect_fps == 2.0


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI ausente")
def test_compose_config_merges_gpu_override() -> None:
    """``docker compose config`` só valida/mescla os arquivos; não sobe nada."""
    docker = shutil.which("docker")
    assert docker is not None
    proc = subprocess.run(  # noqa: S603
        [
            docker,
            "compose",
            "-f",
            "docker/compose.yaml",
            "-f",
            "docker/compose.gpu.yaml",
            "config",
            "--format",
            "json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"docker compose indisponível: {proc.stderr.strip()[:200]}")
    services = yaml.safe_load(proc.stdout)["services"]
    worker, api = services["worker"], services["api"]
    assert worker["build"]["dockerfile"] == "docker/worker.gpu.Dockerfile"
    assert worker["environment"]["CTRLF_PROFILE"] == "gpu"
    assert worker["environment"]["REDIS_URL"] == "redis://redis:6379/0"  # herdado do base
    assert api["environment"]["CTRLF_PROFILE"] == "cpu"
    assert api["build"]["dockerfile"] == "docker/api.Dockerfile"


def test_peak_vram_uses_torch_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 1536 * 2**20)
    assert bench.peak_vram_mb() == pytest.approx(1536.0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert bench.peak_vram_mb() is None
