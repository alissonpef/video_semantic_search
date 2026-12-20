"""E10 / A2.7: moment retrieval zero-shot (SigLIP) no subconjunto ``val`` do QVHighlights.

    uv run ctrlf eval qvh --ids configs/eval/qvh/val_subset_ids.txt --mlflow

Imprime R1@0.5 e R1@0.7 (sem limiar de aprovação — PRD 6.4) e grava eval/results/e10.json.
Precisa das anotações oficiais e dos vídeos locais (veja docs/guides/evaluation.md);
sem eles, sai com código 2. ``--make-subset N`` regera a lista de qids (determinística)
a partir das anotações.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ctrlf.cli_output import write_message
from ctrlf.config import Settings, models_for_profile
from ctrlf.eval.experiments.e10_qvh import run_e10
from ctrlf.eval.experiments.harness import ExperimentUnavailable, log_mlflow, write_result
from ctrlf.eval.qvh import LocalVideoFrames, load_annotations, make_subset

ROOT = Path.cwd()


def write_subset(annotations: Path, ids_path: Path, n: int) -> int:
    if not annotations.exists():
        write_message(
            f"anotações ausentes: {annotations} (veja docs/guides/evaluation.md)", file=sys.stderr
        )
        return 2
    ids = make_subset(load_annotations(annotations), n)
    header = (
        f"# QVHighlights val: {len(ids)} qids com GT, ordenados por sha256(str(qid)).\n"
        f"# Gerado por: uv run ctrlf eval qvh --make-subset {n} "
        f"--annotations <highlight_val_release.jsonl>\n"
    )
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(header + "".join(f"{q}\n" for q in ids), encoding="utf-8")
    write_message(f"{len(ids)} qids -> {ids_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ids", type=Path, default=ROOT / "configs/eval/qvh/val_subset_ids.txt")
    ap.add_argument(
        "--annotations", type=Path, default=ROOT / "data/qvh/highlight_val_release.jsonl"
    )
    ap.add_argument("--videos-dir", type=Path, default=ROOT / "data/qvh/videos")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "eval/results")
    ap.add_argument("--make-subset", type=int, default=0, metavar="N")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.make_subset:
        return write_subset(args.annotations, args.ids, args.make_subset)

    settings = Settings()
    if not args.videos_dir.is_dir():
        write_message(
            f"diretório de vídeos ausente: {args.videos_dir} (PENDENTE usuário)", file=sys.stderr
        )
        return 2
    from ctrlf.embed import get_image_embedder, get_visual_text_embedder  # noqa: PLC0415

    model = (
        "fake"
        if settings.fake_models
        else models_for_profile(settings.profile, settings.models_yaml)["visual"]["hf_id"]
    )
    try:
        result = run_e10(
            args.annotations,
            args.ids,
            LocalVideoFrames(args.videos_dir),
            get_image_embedder(settings),
            get_visual_text_embedder(settings),
            args.out_dir,
            model=model,
        )
    except ExperimentUnavailable as exc:
        write_message(str(exc), file=sys.stderr)
        return 2
    m = result.metrics
    write_message(f"QVHighlights val (n={int(m['n'])}, sem vídeo: {int(m['n_missing'])})")
    write_message(f"R1@0.5 = {m['r1@0.5']:.4f}")
    write_message(f"R1@0.7 = {m['r1@0.7']:.4f}")
    json_path = write_result(result, args.out_dir)
    if args.mlflow:
        log_mlflow(result, json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
