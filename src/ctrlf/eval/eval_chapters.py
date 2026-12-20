"""Avaliação das fronteiras de capítulos (PRD 6.2/6.7, critério A2.2) contra uma API em execução.

Uso:
    uv run ctrlf eval chapters --gt configs/eval/golden/chapters_gt.jsonl --mlflow

Os vídeos do GT precisam estar indexados com ``title == video_key`` (mesma convenção de
``ctrlf.eval.eval_golden``) e com capítulos gerados (``INDEX_CHAPTERS=true`` ou
``--regenerate``). Escreve ``eval/results/chapters_latest.json``. Sem GT anotado: exit 2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.chapters import (
    BoundaryScore,
    ChapterGT,
    aggregate,
    boundaries_from_chapters,
    boundary_f1,
    load_gt,
)

ROOT = Path.cwd()
JOB_TIMEOUT_S = 1800.0


def wait_job(client: httpx.Client, job_id: str) -> str:
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while time.monotonic() < deadline:
        status = str(client.get(f"/jobs/{job_id}").json()["status"])
        if status in ("succeeded", "failed", "cancelled"):
            return status
        time.sleep(2.0)
    return "timeout"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gt", type=Path, default=ROOT / "configs/eval/golden/chapters_gt.jsonl")
    ap.add_argument("--api", default=Settings().ctrlf_api_url)
    ap.add_argument("--out", type=Path, default=ROOT / "eval/results/chapters_latest.json")
    ap.add_argument("--tolerance", type=float, default=5.0)
    ap.add_argument("--regenerate", action="store_true", help="regera os capítulos antes de medir")
    ap.add_argument("--provider-chain", default="ollama,none")
    ap.add_argument("--mlflow", action="store_true")
    return ap.parse_args(argv)


def _eval_video(
    client: httpx.Client,
    item: ChapterGT,
    vid: str,
    args: argparse.Namespace,
    sources: Counter[str],
) -> tuple[BoundaryScore, dict[str, Any]]:
    if args.regenerate:
        chain = [p for p in args.provider_chain.split(",") if p]
        res = client.post(f"/videos/{vid}/chapters:regenerate", json={"provider_chain": chain})
        res.raise_for_status()
        if (status := wait_job(client, res.json()["job_id"])) != "succeeded":
            raise RuntimeError(f"regeneração de {item.video_key} terminou como {status}")
    res = client.get(f"/videos/{vid}/chapters")
    res.raise_for_status()
    chapters = res.json()["chapters"]
    sources.update(c["source"] for c in chapters)
    pred = boundaries_from_chapters(chapters)
    score = boundary_f1(pred, item.boundaries, args.tolerance)
    row = {"video_key": item.video_key, "pred": pred, "gt": item.boundaries, **vars(score)}
    write_message(
        f"{item.video_key:30s} F1={score.f1:.3f} P={score.precision:.3f}"
        f" R={score.recall:.3f} capítulos={len(chapters)}"
    )
    return score, row


def _write_report(
    args: argparse.Namespace,
    scores: list[BoundaryScore],
    sources: Counter[str],
    per_video: list[dict[str, Any]],
) -> None:
    summary = aggregate(scores)
    provider = sources.most_common(1)[0][0] if sources else "none"
    report = {"summary": summary, "provider": provider, "per_video": per_video}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_message(json.dumps(summary, indent=2))
    write_message(f"f1_at_5s = {summary['f1_at_5s']:.3f} (meta [META] >= 0.50)")
    if args.mlflow:
        import mlflow  # noqa: PLC0415

        mlflow.set_experiment("chapters-eval")
        with mlflow.start_run(run_name=f"chapters-{int(time.time())}"):
            mlflow.log_params({"provider": provider, "tolerance_s": args.tolerance})
            for key, value in summary.items():
                mlflow.log_metric(key, float(value))
            mlflow.log_artifact(str(args.out))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    gt = load_gt(args.gt)
    if not gt:
        write_message(
            f"PENDENTE (usuário): {args.gt} não existe ou está vazio. Anote as fronteiras de"
            " capítulos de 5 vídeos próprios (formato em docs/guides/evaluation.md)"
            " e rode de novo.",
            file=sys.stderr,
        )
        return 2

    with httpx.Client(base_url=args.api, timeout=60) as client:
        videos = client.get("/videos", params={"status": "ready"})
        videos.raise_for_status()
        key_to_id = {v["title"]: v["id"] for v in videos.json() if v["title"]}
        if missing := sorted({g.video_key for g in gt} - set(key_to_id)):
            write_message(
                f"vídeos do GT não indexados (título ≠ video_key): {missing}", file=sys.stderr
            )
            return 2
        per_video: list[dict[str, Any]] = []
        scores: list[BoundaryScore] = []
        sources: Counter[str] = Counter()
        for item in gt:
            try:
                score, row = _eval_video(client, item, key_to_id[item.video_key], args, sources)
            except RuntimeError as exc:
                write_message(str(exc), file=sys.stderr)
                return 1
            scores.append(score)
            per_video.append(row)

    _write_report(args, scores, sources, per_video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
