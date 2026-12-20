"""Avaliação no golden set (E1, E2, E3 — PRD 6.3) contra uma API em execução.

Uso:
    uv run ctrlf eval golden --golden configs/eval/golden/golden_v1.jsonl \
        --modes visual,speech,hybrid --mlflow
    # A2.7: só o split de teste (50/50 determinístico por hash do qid)
    uv run ctrlf eval golden --modes visual,speech,hybrid --split test --mlflow
    # E8: grade de pesos RRF no split tune, julgada no test (só imprime a recomendação)
    uv run ctrlf eval golden --grid e8 --mlflow

Os vídeos precisam estar indexados com ``title == video_key`` (use ``--ingest`` para enviar os
arquivos de ``data/raw`` e esperar a indexação). Escreve ``eval/results/latest.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.experiments.split import SPLITS, select_split
from ctrlf.eval.golden import GoldenQuery, VideoEntry, load_queries, read_videos
from ctrlf.eval.metrics import (
    QueryResult,
    RankedHit,
    aggregate,
    evaluate,
    parallel_pairs,
    summarize,
    table,
)

log = logging.getLogger("eval_golden")
ROOT = Path.cwd()

# E1: fala — BM25 só vs e5 só vs RRF dos dois (pesos da requisição).
E1_VARIANTS: dict[str, dict[str, float]] = {
    "bm25": {"visual": 0, "speech_sem": 0, "speech_bm25": 1},
    "e5": {"visual": 0, "speech_sem": 1, "speech_bm25": 0},
    "bm25+e5": {"visual": 0, "speech_sem": 1, "speech_bm25": 0.7},
}


def video_map(client: httpx.Client) -> dict[str, str]:
    """``video_id -> video_key`` (a chave do manifesto vai no título)."""
    res = client.get("/videos", params={"status": "ready"})
    res.raise_for_status()
    return {v["id"]: v["title"] for v in res.json() if v["title"]}


LICENSES = {"pexels": "pexels", "own": "own"}
JOB_TIMEOUT_S = 3600.0


def local_path(entry: VideoEntry, raw_dir: Path) -> Path:
    """Mesma convenção de ``ctrlf.tools.download_pexels``."""
    return raw_dir / f"{entry.video_key}.mp4" if entry.source == "pexels" else raw_dir / entry.ref


def wait_job(client: httpx.Client, job_id: str, timeout_s: float = JOB_TIMEOUT_S) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            return str(job["status"])
        time.sleep(2.0)
    return "timeout"


def ingest(client: httpx.Client, videos: Sequence[VideoEntry], raw_dir: Path) -> None:
    """Envia cada vídeo do manifesto (título = video_key) e espera a indexação terminar."""
    for entry in videos:
        path = local_path(entry, raw_dir)
        if not path.exists():
            raise SystemExit(f"arquivo ausente: {path} (rode ctrlf.tools.download_pexels)")
        options = {"title": entry.video_key, "license": LICENSES.get(entry.source, "unknown")}
        with path.open("rb") as fh:
            res = client.post(
                "/videos/upload",
                files={"file": (path.name, fh, "video/mp4")},
                data={"options": json.dumps(options)},
                timeout=600,
            )
        res.raise_for_status()
        body = res.json()
        log.info(
            "%s -> %s%s",
            entry.video_key,
            body["video_id"],
            " (já existia)" if body["deduplicated"] else "",
        )
        if body["job_id"] and (status := wait_job(client, body["job_id"])) != "succeeded":
            raise SystemExit(f"indexação de {entry.video_key} terminou como {status}")


def make_search(
    client: httpx.Client,
    id_to_key: dict[str, str],
    mode: str,
    weights: dict[str, float] | None,
    top_k: int,
) -> Callable[[GoldenQuery], list[RankedHit]]:
    def search(q: GoldenQuery) -> list[RankedHit]:
        body: dict[str, Any] = {"query": q.query, "mode": mode, "top_k": top_k}
        if weights:
            body["weights"] = weights
        res = client.post("/search", json=body)
        res.raise_for_status()
        return [
            RankedHit(id_to_key.get(h["video_id"], h["video_id"]), h["t_best"])
            for h in res.json()["hits"]
        ]

    return search


class MissingVideos(RuntimeError):
    pass


def run_eval(
    client: httpx.Client,
    queries: Sequence[GoldenQuery],
    modes: Sequence[str],
    top_k: int,
    weights: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, list[QueryResult]]]:
    """E1 (fala), E2 (modos) e E3 (PT vs EN) sobre uma API já com os vídeos indexados.

    ``weights`` (opcional) vai na requisição dos modos de ``modes`` (o E1 usa os próprios pesos).
    """
    id_to_key = video_map(client)
    missing = {r.video_key for q in queries for r in q.relevant} - set(id_to_key.values())
    if missing:
        raise MissingVideos(
            f"vídeos do golden não indexados (título ≠ video_key): {sorted(missing)}"
        )
    runs: dict[str, list[QueryResult]] = {}
    report: dict[str, Any] = {}
    for mode in modes:
        runs[mode] = evaluate(queries, make_search(client, id_to_key, mode, weights, top_k))
        breakdown = aggregate(runs[mode])
        report[mode] = breakdown["all"]
        report[f"{mode}_breakdown"] = breakdown
    speech_qs = [q for q in queries if q.type == "speech"]
    report["E1"] = {
        name: summarize(
            [
                r.rank
                for r in evaluate(speech_qs, make_search(client, id_to_key, "speech", w, top_k))
            ]
        )
        for name, w in E1_VARIANTS.items()
    }
    pairs = parallel_pairs(queries)
    ranks = {r.query.qid: r.rank for r in runs.get("visual", [])}
    if pairs and ranks:
        pt = summarize([ranks[p.qid] for p, _ in pairs])
        en = summarize([ranks[e.qid] for _, e in pairs])
        report["E3"] = {
            "pt": pt,
            "en": en,
            "n_pairs": len(pairs),
            "gap_pt_recall@5": round(en["recall@5"] - pt["recall@5"], 4),
        }
    return report, runs


def write_per_query(path: Path, runs: dict[str, list[QueryResult]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run", "qid", "type", "lang", "query", "rank", "top1_video", "top1_t"])
        for name, results in runs.items():
            for r in results:
                top = r.hits[0] if r.hits else None
                writer.writerow(
                    [
                        name,
                        r.query.qid,
                        r.query.type,
                        r.query.lang,
                        r.query.query,
                        r.rank or "",
                        top.video_key if top else "",
                        top.t_best if top else "",
                    ]
                )


WEIGHT_KEYS = ("visual", "speech_sem", "speech_bm25")
# Metas v1 (PRD 6.4 / A2.7) — [META], só impressas, nunca alteram o código de saída.
V1_TARGETS = {"recall@5": 0.70, "mrr@10": 0.55}


def parse_weights(text: str | None) -> dict[str, float] | None:
    """``"1,1,0.7"`` -> ``{"visual": 1.0, "speech_sem": 1.0, "speech_bm25": 0.7}``."""
    if not text:
        return None
    parts = [float(p) for p in text.split(",")]
    if len(parts) != len(WEIGHT_KEYS):
        raise ValueError("--weights espera 3 valores: visual,speech_sem,speech_bm25")
    return dict(zip(WEIGHT_KEYS, parts, strict=True))


def v1_checks(report: dict[str, Any]) -> list[str]:
    """Linhas de conferência das metas v1 (A2.7) com os números medidos."""
    lines = []
    if "hybrid" in report:
        for key, target in V1_TARGETS.items():
            value = report["hybrid"][key]
            flag = "OK" if value >= target else "ABAIXO DA META"
            lines.append(f"hybrid.{key} = {value:.3f} (meta >= {target}) {flag}")
    mixed = {
        m: report[f"{m}_breakdown"].get("type:mixed")
        for m in ("visual", "speech", "hybrid")
        if f"{m}_breakdown" in report
    }
    if all(mixed.get(m) for m in ("visual", "speech", "hybrid")):
        best = max(mixed["visual"]["recall@10"], mixed["speech"]["recall@10"])
        value = mixed["hybrid"]["recall@10"]
        flag = "OK" if value > best else "NÃO SUPERA"
        lines.append(
            f"mixed: hybrid.recall@10 = {value:.3f} vs max(visual,speech) = {best:.3f} "
            f"(meta: estritamente maior) {flag}"
        )
    return lines


def run_grid(client: httpx.Client, queries: Sequence[GoldenQuery], top_k: int):  # type: ignore[no-untyped-def]
    """E8: grade de pesos no split tune, comparação no test (só imprime a recomendação)."""
    from ctrlf.eval.experiments.e8_weights import evaluator_from_searcher, run_e8  # noqa: PLC0415

    id_to_key = video_map(client)
    missing = {r.video_key for q in queries for r in q.relevant} - set(id_to_key.values())
    if missing:
        raise MissingVideos(
            f"vídeos do golden não indexados (título ≠ video_key): {sorted(missing)}"
        )
    evaluator = evaluator_from_searcher(
        lambda w: make_search(client, id_to_key, "hybrid", dict(w), top_k)
    )
    result, _ = run_e8(queries, evaluator, {"top_k": top_k})
    return result


def log_mlflow(report: dict[str, Any], csv_path: Path, args: argparse.Namespace) -> None:
    import mlflow  # noqa: PLC0415

    mlflow.set_experiment("search-eval")
    with mlflow.start_run(run_name=f"golden-{int(time.time())}"):
        mlflow.log_params({"modes": args.modes, "top_k": args.top_k, "golden": args.golden.name})
        mlflow.log_params(
            {"split": getattr(args, "split", "all"), "weights": getattr(args, "weights", "") or ""}
        )
        for mode in args.modes.split(","):
            for key, value in report[mode].items():
                mlflow.log_metric(f"{mode}.{key.replace('@', '_at_')}", value)
        mlflow.log_artifact(str(csv_path))
        mlflow.log_artifact(str(args.out))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--golden", type=Path, default=ROOT / "configs/eval/golden/golden_v1.jsonl")
    ap.add_argument("--videos", type=Path, default=ROOT / "configs/eval/golden/videos.csv")
    ap.add_argument("--api", default=Settings().ctrlf_api_url)
    ap.add_argument("--modes", default="visual,speech,hybrid")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "eval/results/latest.json")
    ap.add_argument("--mlflow", action="store_true")
    ap.add_argument("--ingest", action="store_true", help="envia data/raw/* e espera indexar")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    ap.add_argument(
        "--split",
        choices=SPLITS,
        default="all",
        help="split 50/50 determinístico por hash do qid (estratificado por type)",
    )
    ap.add_argument("--weights", default=None, help="pesos RRF visual,speech_sem,speech_bm25")
    ap.add_argument(
        "--grid",
        choices=["e8"],
        default=None,
        help="E8: grade de pesos no split tune e comparação no test (ignora --split/--weights)",
    )
    return ap.parse_args(argv)


def _write_golden_report(
    args: argparse.Namespace,
    queries: list[GoldenQuery],
    report: dict[str, Any],
    runs: dict[str, list[QueryResult]],
    weights: dict[str, float] | None,
) -> None:
    report["split"] = args.split
    if weights:
        report["weights"] = weights
    write_message(f"split={args.split} ({len(queries)} queries)")
    write_message(table({m: report[m] for m in args.modes.split(",")}))
    if lines := v1_checks(report):
        write_message("\nMetas v1 [META]:\n" + "\n".join(lines))
    write_message("\nE1 (fala):\n" + table(report["E1"]))
    if "E3" in report:
        write_message(
            f"\nE3: gap PT (R@5 EN - PT) = {report['E3']['gap_pt_recall@5']:+.3f}"
            f" em {report['E3']['n_pairs']} pares"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = args.out.with_name("per_query.csv")
    write_per_query(csv_path, runs)
    if args.mlflow:
        log_mlflow(report, csv_path, args)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    queries = load_queries(args.golden)
    if not queries:
        write_message("golden set vazio: veja docs/guides/evaluation.md", file=sys.stderr)
        return 2
    weights = parse_weights(args.weights)
    with httpx.Client(base_url=args.api, timeout=60) as client:
        if args.ingest:
            ingest(client, read_videos(args.videos), args.raw_dir)
        try:
            if args.grid:
                from ctrlf.eval.experiments.harness import log_mlflow as log_experiment  # noqa: PLC0415
                from ctrlf.eval.experiments.harness import write_result  # noqa: PLC0415

                result = run_grid(client, queries, args.top_k)
                result.params["golden"] = args.golden.name
                out = write_result(result, args.out.parent)
                write_message(result.details["recommendation"] + f"\nresultado: {out}")
                if args.mlflow:
                    log_experiment(result, out)
                return 0
            queries = select_split(queries, args.split)
            report, runs = run_eval(client, queries, args.modes.split(","), args.top_k, weights)
        except MissingVideos as exc:
            write_message(str(exc), file=sys.stderr)
            return 2

    _write_golden_report(args, queries, report, runs, weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
