"""E9 / PRD 6.5: avaliação da identificação (top-1, top-5, ECE) e calibração isotônica.

uv run ctrlf eval identify --gt data/eval/crops_gt.jsonl \
    --providers none,ollama --calibrate --mlflow

Formato de ``data/eval/crops_gt.jsonl`` (uma linha JSON por clique anotado; 100 cliques):
    {"video_key": "pexels_0001", "t": 5.0, "x": 0.52, "y": 0.61, "label_pt": "caneca",
     "aliases": ["xícara"]}
``video_key`` é o título do vídeo indexado (mesma convenção do ``eval_golden.py``);
``x``/``y`` são normalizados em [0, 1]; ``aliases`` (opcional) lista sinônimos aceitos.

Para cada provedor, chama ``POST /identify`` de uma API em execução. Acerto top-1:
``final_label_pt`` igual ao rótulo (ou a um alias), sem acento/caixa; top-5: rótulo entre
``final_label_pt`` e os 5 primeiros candidatos. ECE com 10 bins sobre ``confidence``.
``--calibrate`` ajusta a isotônica no último provedor da lista (ou ``--calibrate-provider``),
grava ``models/calibration/identify_isotonic.pkl`` (+ ``.json`` lido pela API) e reporta o ECE
antes/depois (depois = validação cruzada 5-fold). Com menos de 100 amostras não calibra.
Sem anotações o script termina com código 2.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from ctrlf.bench.metrics import latency_summary
from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.calibration import (
    MIN_SAMPLES,
    CropGT,
    cross_val_calibrated,
    expected_calibration_error,
    feedback_pairs,
    fit_isotonic,
    load_crops_gt,
    save_calibration,
)
from ctrlf.vlm.zeroshot import normalize_label

ROOT = Path.cwd()
TOP1_TARGET, ECE_TARGET = 0.70, 0.15


def video_ids_by_key(client: httpx.Client) -> dict[str, str]:
    res = client.get("/videos", params={"status": "ready"})
    res.raise_for_status()
    return {v["title"]: v["id"] for v in res.json() if v["title"]}


def accepted(row: CropGT) -> set[str]:
    return {normalize_label(label) for label in [row.label_pt, *row.aliases]}


def score(row: CropGT, body: dict[str, Any]) -> tuple[bool, bool]:
    ok = accepted(row)
    top1 = normalize_label(body["final_label_pt"]) in ok
    labels = [body["final_label_pt"], *(c["label_pt"] for c in body["candidates"][:5])]
    return top1, top1 or any(normalize_label(label) in ok for label in labels)


def run_provider(
    client: httpx.Client, rows: list[CropGT], ids: dict[str, str], provider: str
) -> dict[str, Any]:
    conf: list[float] = []
    top1: list[bool] = []
    top5: list[bool] = []
    latencies: list[float] = []
    for row in rows:
        payload = {
            "video_id": ids[row.video_key],
            "t": row.t,
            "x": row.x,
            "y": row.y,
            "provider": provider,
        }
        t0 = time.perf_counter()
        res = client.post("/identify", json=payload)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        res.raise_for_status()
        body = res.json()
        hit1, hit5 = score(row, body)
        conf.append(float(body["confidence"]))
        top1.append(hit1)
        top5.append(hit5)
    n = len(rows)
    return {
        "n": n,
        "top1": sum(top1) / n,
        "top5": sum(top5) / n,
        "ece": expected_calibration_error(conf, top1),
        "latency": latency_summary(latencies),
        "_pairs": list(zip(conf, top1, strict=True)),
    }


def calibrate(pairs: list[tuple[float, bool]], out_dir: Path) -> dict[str, Any]:
    conf = [c for c, _ in pairs]
    hits = [h for _, h in pairs]
    report: dict[str, Any] = {"n": len(pairs), "ece_before": expected_calibration_error(conf, hits)}
    if len(pairs) < MIN_SAMPLES:
        report["skipped"] = f"{len(pairs)} amostras < {MIN_SAMPLES}: calibração NÃO aplicada"
        return report
    calibrator, model = fit_isotonic(conf, hits)
    report["ece_after"] = expected_calibration_error(
        cross_val_calibrated(conf, hits).tolist(), hits
    )
    report["ece_after_in_sample"] = expected_calibration_error([calibrator(c) for c in conf], hits)
    report["artifact"] = str(save_calibration(calibrator, model, out_dir))
    return report


def log_mlflow(report: dict[str, Any], args: argparse.Namespace, results_path: Path) -> None:
    import mlflow  # noqa: PLC0415

    mlflow.set_experiment("identify-eval")
    with mlflow.start_run(run_name=f"identify-{int(time.time())}"):
        mlflow.log_params({"providers": args.providers, "gt": args.gt.name})
        for provider, metrics in report["providers"].items():
            mlflow.log_metrics(
                {
                    f"{provider}.top1": metrics["top1"],
                    f"{provider}.top5": metrics["top5"],
                    f"{provider}.ece": metrics["ece"],
                    f"{provider}.latency_p95_ms": metrics["latency"]["p95_ms"],
                }
            )
        cal = report.get("calibration") or {}
        for key in ("ece_before", "ece_after"):
            if key in cal:
                mlflow.log_metric(key, cal[key])
        if "artifact" in cal:
            mlflow.log_artifact(cal["artifact"])
        mlflow.log_artifact(str(results_path))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gt", type=Path, default=ROOT / "data/eval/crops_gt.jsonl")
    ap.add_argument("--api", default=Settings().ctrlf_api_url)
    ap.add_argument("--providers", default="none,ollama")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calibrate-provider", default=None)
    ap.add_argument(
        "--feedback-db",
        type=Path,
        default=None,
        help="soma os 👍/👎 da tabela identifications às amostras de calibração",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models/calibration")
    ap.add_argument("--results", type=Path, default=ROOT / "eval/results/identify_latest.json")
    ap.add_argument("--mlflow", action="store_true")
    return ap.parse_args(argv)


def _load_feedback_pairs(db_path: Path) -> list[tuple[float, bool]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows_fb = conn.execute(
            "SELECT result_json, user_feedback FROM identifications WHERE user_feedback IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    return feedback_pairs(rows_fb)


def _write_identify_report(args: argparse.Namespace, report: dict[str, Any]) -> None:
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_message(json.dumps(report, indent=2, ensure_ascii=False))
    for provider, metrics in report["providers"].items():
        write_message(
            f"{provider}: top1={metrics['top1']:.3f} top5={metrics['top5']:.3f} "
            f"ece={metrics['ece']:.3f} (meta top1 >= {TOP1_TARGET})"
        )
    cal = report.get("calibration")
    if cal and "ece_after" in cal:
        write_message(
            f"ECE {cal['ece_before']:.3f} -> {cal['ece_after']:.3f} (meta <= {ECE_TARGET}); "
            f"artefato: {cal['artifact']}"
        )
    elif cal:
        write_message(cal["skipped"])
    if args.mlflow:
        log_mlflow(report, args, args.results)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.gt.is_file():
        write_message(
            f"anotações ausentes: {args.gt}. Crie o JSONL (formato no topo deste script).",
            file=sys.stderr,
        )
        return 2
    try:
        rows = load_crops_gt(args.gt)
    except ValueError as exc:
        write_message(f"anotações inválidas: {exc}", file=sys.stderr)
        return 2
    if not rows:
        write_message(f"{args.gt} não tem cliques anotados (a meta do PRD é 100).", file=sys.stderr)
        return 2
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    with httpx.Client(base_url=args.api, timeout=120) as client:
        ids = video_ids_by_key(client)
        if missing := sorted({r.video_key for r in rows} - ids.keys()):
            write_message(f"vídeos não indexados (título = video_key): {missing}", file=sys.stderr)
            return 2
        results = {p: run_provider(client, rows, ids, p) for p in providers}

    report: dict[str, Any] = {
        "providers": {p: {k: v for k, v in m.items() if k != "_pairs"} for p, m in results.items()}
    }
    if args.calibrate:
        target = args.calibrate_provider or providers[-1]
        pairs = list(results[target]["_pairs"])
        if args.feedback_db:
            pairs += _load_feedback_pairs(args.feedback_db)
        report["calibration"] = {"provider": target, **calibrate(pairs, args.out_dir)}
    _write_identify_report(args, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
