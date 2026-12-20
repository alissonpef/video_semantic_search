"""Dispatch product and development commands without importing model runtimes up front."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module

_COMMANDS: dict[str, dict[str, str]] = {
    "bench": {
        "identify": "ctrlf.bench.bench_identify",
        "index": "ctrlf.bench.bench_index",
        "search": "ctrlf.bench.bench_search",
    },
    "contract": {
        "make-fixture": "ctrlf.tools.make_fixture_video",
        "snapshot": "ctrlf.tools.update_openapi_snapshot",
    },
    "data": {"download-pexels": "ctrlf.tools.download_pexels"},
    "eval": {
        "chapters": "ctrlf.eval.eval_chapters",
        "experiment": "ctrlf.eval.run_experiments",
        "golden": "ctrlf.eval.eval_golden",
        "identify": "ctrlf.eval.eval_identify",
        "qvh": "ctrlf.eval.eval_qvh",
    },
    "jobs": {"wait": "ctrlf.tools.wait_job"},
    "models": {
        "export": "ctrlf.tools.export_onnx",
        "pin": "ctrlf.tools.pin_models",
    },
    "train": {
        "export-siglip": "ctrlf.training.siglip_lora.export",
        "rfdetr": "ctrlf.training.rfdetr_finetune.train",
        "siglip": "ctrlf.training.siglip_lora.train",
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command and propagate its exit status."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="ctrlf", description=__doc__)
    parser.add_argument("group", nargs="?", choices=[*_COMMANDS, "dev"])
    group = parser.parse_args(args[:1]).group
    if group is None:
        parser.print_help()
        return 0
    if group == "dev":
        if len(args) > 1 and args[1] == "frontend":
            from ctrlf.tools.frontend import main as frontend_main  # noqa: PLC0415

            return frontend_main(args[2:])
        from ctrlf.tools.compose import main as compose_main  # noqa: PLC0415

        return compose_main(args[1:])
    commands = _COMMANDS[group]
    group_parser = argparse.ArgumentParser(prog=f"ctrlf {group}")
    group_parser.add_argument("command", nargs="?", choices=commands)
    command = group_parser.parse_args(args[1:2]).command
    if command is None:
        group_parser.print_help()
        return 0
    module = import_module(commands[command])
    return int(module.main(args[2:]))


if __name__ == "__main__":
    raise SystemExit(main())
