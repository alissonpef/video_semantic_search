"""Preenche as `revision` de configs/models.yaml com o SHA atual de cada modelo no Hugging Face."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from huggingface_hub import HfApi

from ctrlf.cli_output import write_message

ROOT = Path.cwd()
LINE = re.compile(r"hf_id:\s*(?P<id>[\w.\-]+/[\w.\-]+),\s*revision:\s*\"(?P<rev>[^\"]*)\"")


def pin(path: Path, check_only: bool = False) -> int:
    api = HfApi()
    text = path.read_text(encoding="utf-8")
    cache: dict[str, str] = {}

    def repl(match: re.Match[str]) -> str:
        model_id = match.group("id")
        if model_id not in cache:
            cache[model_id] = api.model_info(model_id).sha or ""
        return match.group(0).replace(f'"{match.group("rev")}"', f'"{cache[model_id]}"')

    new_text = LINE.sub(repl, text)
    for model_id, sha in cache.items():
        write_message(f"{model_id} -> {sha}")
    if new_text != text and not check_only:
        path.write_text(new_text, encoding="utf-8")
        write_message(f"atualizado: {path}")
    return 0 if new_text == text or not check_only else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument(
        "--check", action="store_true", help="falha se houver revision desatualizada"
    )
    args = parser.parse_args(argv)
    return pin(args.models, args.check)


if __name__ == "__main__":
    raise SystemExit(main())
