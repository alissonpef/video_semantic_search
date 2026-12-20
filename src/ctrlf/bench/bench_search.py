"""RNF-03/07: /search (p50/p95/p99) and /health latency against a running API.

uv run ctrlf bench search --n 200 --mlflow          # search (target p95 <= 1000 ms cpu)
uv run ctrlf bench search --n 200 --health          # /health (target p95 < 100 ms)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import httpx

from ctrlf.bench.metrics import latency_summary, time_calls
from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.golden import load_queries

ROOT = Path.cwd()
FALLBACK_QUERIES = [
    "carro vermelho",
    "pessoa andando",
    "praia",
    "cozinha",
    "gradiente descendente",
    "overfitting",
    "a person walking",
    "mar azul",
    "cachorro",
    "computador",
]
MODES = ("visual", "speech", "hybrid")
TARGETS = {"search": 1000.0, "health": 100.0}  # ms (cpu profile)


def pick_queries(golden: Path) -> list[str]:
    if golden.exists():
        queries = [q.query for q in load_queries(golden)]
        if queries:
            return queries
    return FALLBACK_QUERIES


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--api", default=Settings().ctrlf_api_url)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--golden", type=Path, default=ROOT / "configs/eval/golden/golden_v1.jsonl")
    ap.add_argument("--health", action="store_true", help="measure GET /health instead of /search")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    with httpx.Client(base_url=args.api, timeout=30) as client:
        if args.health:

            def call(i: int) -> httpx.Response:  # noqa: ARG001
                return client.get("/health")

            name = "health"
        else:
            cycle = list(itertools.product(pick_queries(args.golden), MODES))

            def call(i: int) -> httpx.Response:
                query, mode = cycle[i % len(cycle)]
                res = client.post("/search", json={"query": query, "mode": mode, "top_k": 10})
                res.raise_for_status()
                return res

            name = "search"
        time_calls(call, args.warmup)  # warm up models/caches
        summary = latency_summary(time_calls(call, args.n))
    write_message(json.dumps({name: summary}, indent=2))
    ok = summary["p95_ms"] <= TARGETS[name]
    write_message(
        f"p95 {summary['p95_ms']} ms (target <= {TARGETS[name]}): {'OK' if ok else 'ABOVE TARGET'}"
    )
    if args.mlflow:
        import mlflow  # noqa: PLC0415

        mlflow.set_experiment("search-latency")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"endpoint": name, "n": args.n, "api": args.api})
            mlflow.log_metrics(summary)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
