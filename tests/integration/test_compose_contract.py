"""Contrato do compose (PRD 5.15): serviços, portas, imagens fixadas e override de GPU."""

from __future__ import annotations

import re
import subprocess

import pytest
import yaml

from ctrlf.tools import compose
from tests.conftest import ROOT


def load(name: str) -> dict:
    return yaml.safe_load(
        (ROOT / ("docker" if name.startswith("compose.") else "") / name).read_text(
            encoding="utf-8"
        )
    )


def test_services_and_ports() -> None:
    services = load("compose.yaml")["services"]
    assert set(services) == {"redis", "chroma", "api", "worker", "mlflow"}
    assert "8000:8000" in services["api"]["ports"]
    assert services["mlflow"]["profiles"] == ["mlops"]


def test_images_are_pinned() -> None:
    services = load("compose.yaml")["services"]
    for name in ("redis", "chroma", "mlflow"):
        image = services[name]["image"]
        assert ":" in image and not image.endswith(":latest") and "<" not in image, image
    assert re.fullmatch(
        r"chromadb/chroma:\d+\.\d+\.\d+@sha256:[a-f0-9]{64}", services["chroma"]["image"]
    )


def test_gpu_override() -> None:
    worker = load("compose.gpu.yaml")["services"]["worker"]
    assert worker["build"]["dockerfile"] == "docker/worker.gpu.Dockerfile"
    assert worker["environment"]["CTRLF_PROFILE"] == "gpu"
    device = worker["deploy"]["resources"]["reservations"]["devices"][0]
    assert device["driver"] == "nvidia" and "gpu" in device["capabilities"]


def test_dockerfiles_install_required_tools() -> None:
    worker = (ROOT / "docker/worker.Dockerfile").read_text(encoding="utf-8")
    assert "ffmpeg" in worker and "deno" in worker.lower()
    version = re.search(r"DENO_VERSION=(\d+)\.(\d+)", worker)
    assert version and (int(version[1]), int(version[2])) >= (2, 3)  # exigência do yt-dlp
    assert "cudnn" in (ROOT / "docker/worker.gpu.Dockerfile").read_text(encoding="utf-8")
    assert "ffmpeg" in (ROOT / "docker/api.Dockerfile").read_text(encoding="utf-8")


def test_env_example_has_no_secrets() -> None:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^GEMINI_API_KEY=$", text, re.MULTILINE)
    assert re.search(r"^PEXELS_API_KEY=$", text, re.MULTILINE)
    assert "ENABLE_YOUTUBE_INGEST=false" in text


def test_ci_compose_override_uses_fake_models_without_gpu() -> None:
    ci = load("compose.ci.yaml")["services"]
    for svc in ("api", "worker"):
        env = ci[svc]["environment"]
        assert str(env["CTRLF_FAKE_MODELS"]) == "1"
        assert env["CTRLF_PROFILE"] == "cpu"
        assert "deploy" not in ci[svc]


def test_github_workflows_and_dependabot_valid_yaml() -> None:
    ci = load(".github/workflows/ci.yml")
    assert set(ci["jobs"]) == {"check", "hooks"}
    assert ci["permissions"] == {"contents": "read"}

    nightly = load(".github/workflows/nightly-models.yml")
    assert "schedule" in nightly[True] or "schedule" in nightly.get("on", {})
    assert nightly["permissions"] == {"contents": "read"}

    dep = load(".github/dependabot.yml")
    assert dep["version"] == 2
    ecosystems = {u["package-ecosystem"] for u in dep["updates"]}
    assert {"uv", "github-actions", "docker", "npm"}.issubset(ecosystems)
    assert all(u["schedule"]["interval"] == "weekly" for u in dep["updates"])


def test_dev_command_places_profile_before_up_and_tears_down_all_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(compose.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(compose.subprocess, "run", fake_run)
    assert compose.main(["up", "--gpu", "--mlops", "--no-deps"]) == 0
    assert compose.main(["down", "-v"]) == 0
    up, down = commands
    assert up == [
        "docker",
        "compose",
        "-f",
        "docker/compose.yaml",
        "-f",
        "docker/compose.gpu.yaml",
        "--profile",
        "mlops",
        "up",
        "-d",
        "--build",
        "--no-deps",
    ]
    assert down == [
        "docker",
        "compose",
        "-f",
        "docker/compose.yaml",
        "--profile",
        "*",
        "down",
        "-v",
    ]
