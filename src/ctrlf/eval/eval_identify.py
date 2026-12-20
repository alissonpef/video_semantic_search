"""E9 / PRD 6.5: identification evaluation (top-1, top-5, ECE) and isotonic calibration.

uv run ctrlf eval identify --gt data/eval/crops_gt.jsonl \
    --providers none,ollama --calibrate --mlflow

Format of ``data/eval/crops_gt.jsonl`` (one JSON line per annotated click; 100 clicks):
    {"video_key": "pexels_0001", "t": 5.0, "x": 0.52, "y": 0.61, "label_pt": "caneca",
     "aliases": ["xícara"]}
``video_key`` is the title of the indexed video (same convention as ``eval_golden.py``);
``x``/``y`` are normalized to [0, 1]; ``aliases`` (optional) lists accepted synonyms.

For each provider, calls ``POST /identify`` on a running API. Top-1 hit:
``final_label_pt`` equals the label (or an alias), accent/case-insensitive; top-5: label is in
``final_label_pt`` or the top 5 candidates. 10-bin ECE over ``confidence``.
``--calibrate`` fits isotonic regression on the last provider in the list (or
``--calibrate-provider``), writes ``models/calibration/identify_isotonic.pkl`` (+ ``.json`` read
by the API), and reports ECE before/after (after = 5-fold cross-validation). With fewer than 100
samples, calibration is skipped. Without annotations, the script exits with code 2.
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
        report["skipped"] = f"{len(pairs)} samples < {MIN_SAMPLES}: calibration NOT applied"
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
        help="append thumbs up/down feedback from the identifications table to calibration samples",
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
            f"ece={metrics['ece']:.3f} (target top1 >= {TOP1_TARGET})"
        )
    cal = report.get("calibration")
    if cal and "ece_after" in cal:
        write_message(
            f"ECE {cal['ece_before']:.3f} -> {cal['ece_after']:.3f} (target <= {ECE_TARGET}); "
            f"artifact: {cal['artifact']}"
        )
    elif cal:
        write_message(cal["skipped"])
    if args.mlflow:
        log_mlflow(report, args, args.results)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.gt.is_file():
        write_message(
            f"missing annotations: {args.gt}. Create the JSONL (format at the top of this script).",
            file=sys.stderr,
        )
        return 2
    try:
        rows = load_crops_gt(args.gt)
    except ValueError as exc:
        write_message(f"invalid annotations: {exc}", file=sys.stderr)
        return 2
    if not rows:
        write_message(f"{args.gt} has no annotated clicks (PRD target is 100).", file=sys.stderr)
        return 2
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    with httpx.Client(base_url=args.api, timeout=120) as client:
        ids = video_ids_by_key(client)
        if missing := sorted({r.video_key for r in rows} - ids.keys()):
            write_message(f"videos not indexed (title = video_key): {missing}", file=sys.stderr)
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
