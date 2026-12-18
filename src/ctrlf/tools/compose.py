"""Run the project's Compose profiles."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run Compose with the selected project profiles."""
    parser = argparse.ArgumentParser(prog="ctrlf dev", description=__doc__)
    parser.add_argument("action", choices=("up", "down", "config", "logs"))
    parser.add_argument("--gpu", action="store_true", help="Enable the NVIDIA worker")
    parser.add_argument("--ci", "--fake", action="store_true", help="Use deterministic models")
    parser.add_argument("--mlops", action="store_true", help="Enable the MLflow service")
    args, compose_args = parser.parse_known_args(argv)

    docker = shutil.which("docker")
    if not docker:
        parser.error("Docker with the Compose plugin is required.")

    command = [docker, "compose", "-f", "docker/compose.yaml"]
    if args.gpu:
        command.extend(("-f", "docker/compose.gpu.yaml"))
    if args.ci:
        command.extend(("-f", "docker/compose.ci.yaml"))
    if args.action == "down":
        command.extend(("--profile", "*"))
    elif args.mlops:
        command.extend(("--profile", "mlops"))

    command.append(args.action)
    if args.action == "up":
        command.extend(("-d", "--build"))
    return subprocess.run([*command, *compose_args], check=False).returncode  # noqa: S603
