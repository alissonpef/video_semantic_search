"""RNF-15: latência de ``POST /identify`` (p50/p95/p99) contra uma API em execução.

uv run ctrlf bench identify --video-id vid_xxx --n 50 --provider none --mlflow
uv run ctrlf bench identify --video-id vid_xxx --n 20 --provider ollama

Metas (perfil cpu): p95 <= 1500 ms sem VLM; <= 60000 ms com Ollama em CPU (20000 ms em GPU).
Os cliques (t, x, y) são sorteados com semente fixa dentro da duração do vídeo.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from http import HTTPStatus

import httpx

from ctrlf.bench.metrics import latency_summary, time_calls
from ctrlf.cli_output import write_message
from ctrlf.config import Settings

TARGETS_MS = {"none": 1500.0, "ollama": 60000.0, "gemini": 60000.0, "auto": 60000.0}


def clicks(duration_s: float, n: int, seed: int = 0) -> list[tuple[float, float, float]]:
    rng = random.Random(seed)  # noqa: S311
    span = max(duration_s - 0.1, 0.0)
    return [
        (
            round(rng.uniform(0, span), 2),
            round(rng.uniform(0.1, 0.9), 3),
            round(rng.uniform(0.1, 0.9), 3),
        )
        for _ in range(n)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--api", default=Settings().ctrlf_api_url)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--provider", default="none", choices=sorted(TARGETS_MS))
    ap.add_argument("--target-ms", type=float, default=None)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    with httpx.Client(base_url=args.api, timeout=120) as client:
        video = client.get(f"/videos/{args.video_id}")
        if video.status_code != HTTPStatus.OK:
            write_message(f"vídeo {args.video_id} não encontrado na API", file=sys.stderr)
            return 2
        points = clicks(float(video.json().get("duration_s") or 1.0), args.n + args.warmup)

        def call(i: int) -> httpx.Response:
            t, x, y = points[i % len(points)]
            res = client.post(
                "/identify",
                json={"video_id": args.video_id, "t": t, "x": x, "y": y, "provider": args.provider},
            )
            res.raise_for_status()
            return res

        time_calls(call, args.warmup)  # carrega modelos e o cache de embeddings do vocabulário
        summary = latency_summary(time_calls(lambda i: call(i + args.warmup), args.n))
    target = args.target_ms or TARGETS_MS[args.provider]
    write_message(json.dumps({"identify": summary, "provider": args.provider}, indent=2))
    ok = summary["p95_ms"] <= target
    write_message(
        f"p95 {summary['p95_ms']} ms (meta <= {target:g}): {'OK' if ok else 'ACIMA DA META'}"
    )
    if args.mlflow:
        import mlflow  # noqa: PLC0415

        mlflow.set_experiment("identify-eval")
        with mlflow.start_run(run_name=f"latency-{args.provider}"):
            mlflow.log_params({"provider": args.provider, "n": args.n, "api": args.api})
            mlflow.log_metrics({f"latency.{k}": v for k, v in summary.items()})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
