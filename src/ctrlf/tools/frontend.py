"""Run web development commands with the platform's npm executable."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run one web check from the project root."""
    parser = argparse.ArgumentParser(prog="ctrlf dev frontend")
    parser.add_argument("action", choices=("ci", "lint", "typecheck", "build", "test"))
    args = parser.parse_args(argv)
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        parser.error("Install the project's Node.js version and ensure npm is on PATH.")
    command = [npm, "ci"] if args.action == "ci" else [npm, "run", args.action]
    return subprocess.run(command, cwd="frontend", check=False).returncode  # noqa: S603
