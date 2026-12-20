"""RNF-01/04/06: indexing time, peak RAM/VRAM, and storage per hour of video.

    uv run ctrlf bench index --video data/raw/aula_10min.mp4 --profile cpu --mlflow

Runs the pipeline in-process with the profile's models (or fakes if CTRLF_FAKE_MODELS=1) in a
temporary directory. Targets [TARGET]: index_rt_factor <= 1.0, peak_ram_mb <= 8192,
storage_mb_per_hour <= 150.

Visual embed stage only, PyTorch vs ONNX Runtime (A2.5/E6; requires ONNX export):

    uv run ctrlf bench index --stage visual_embed --runtime torch,onnx \
        --profile cpu --mlflow

Without ``--video``, uses 256 deterministic synthetic frames; with ``--video``, samples
``--n-frames`` uniform frames. Measures ms/image, cosine parity, and ``speedup_onnx_cpu`` [>= 1.3].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ctrlf.bench.metrics import run_embed_bench, run_index_bench, synthetic_frames
from ctrlf.cli_output import write_message
from ctrlf.config import Settings

TARGETS = {"index_rt_factor": 1.0, "peak_ram_mb": 8192.0, "storage_mb_per_hour": 150.0}
SPEEDUP_TARGET = 1.3
PARITY_TARGETS = {"cos_mean": 0.999, "cos_min": 0.995}


def _write(report: dict[str, Any], out: Path | None) -> None:
    write_message(json.dumps(report, indent=2, ensure_ascii=False))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def video_frames(video: Path, n: int) -> list[Any]:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    frames = []
    for idx in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def bench_visual_embed(args: argparse.Namespace) -> int:
    from ctrlf.embed import get_image_embedder  # noqa: PLC0415

    runtimes = [r.strip() for r in args.runtime.split(",") if r.strip()]
    if not set(runtimes) <= {"torch", "onnx"}:
        write_message(f"invalid --runtime: {args.runtime}", file=sys.stderr)
        return 2
    base = Settings(ctrlf_profile=args.profile)
    if base.fake_models:
        write_message(
            "CTRLF_FAKE_MODELS=1: runtime benchmark requires real models", file=sys.stderr
        )
        return 2
    embedders = {
        r: get_image_embedder(base.model_copy(update={"embed_runtime": r})) for r in runtimes
    }
    frames = video_frames(args.video, args.n_frames) if args.video else None
    frames = frames or synthetic_frames(args.n_frames)
    report = run_embed_bench(embedders, frames, repeats=args.repeats)
    report["source"] = args.video.name if args.video else "synthetic"  # type: ignore[assignment]
    _write(report, args.out)
    if "speedup_onnx_cpu" in report:
        value = report["speedup_onnx_cpu"]
        flag = "OK" if value >= SPEEDUP_TARGET else "BELOW TARGET"
        write_message(f"speedup_onnx_cpu: {value} (target >= {SPEEDUP_TARGET}) {flag}")
    for key, limit in PARITY_TARGETS.items():
        if (measurement := report.get(f"onnx.{key}")) is not None:
            write_message(
                f"onnx.{key}: {measurement} (target >= {limit}) "
                + ("OK" if measurement >= limit else "FAILED")
            )
    if args.mlflow:
        import mlflow  # noqa: PLC0415

        mlflow.set_experiment("onnx-parity")
        with mlflow.start_run(run_name=f"{args.profile}-visual_embed-{'-'.join(runtimes)}"):
            mlflow.log_params(
                {
                    "profile": args.profile,
                    "runtimes": ",".join(runtimes),
                    "model": "siglip2-vision",
                    "opset": 17,
                    "ep": "CPUExecutionProvider",
                    "source": report["source"],
                }
            )
            mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float))})
    return 0


def bench_full(args: argparse.Namespace) -> int:
    if args.video is None or not args.video.exists():
        write_message(f"video not found: {args.video}", file=sys.stderr)
        return 2
    overrides: dict[str, object] = {"ctrlf_profile": args.profile, "visual_fps": args.visual_fps}
    settings = Settings(**overrides)  # type: ignore[arg-type]
    result = run_index_bench(settings, args.video)
    report = result.as_dict()
    _write(report, args.out)
    for key, limit in TARGETS.items():
        value = report.get(key)
        flag = "OK" if value is not None and value <= limit else "ABOVE TARGET"
        write_message(f"{key}: {value} (target <= {limit}) {flag}")
    if args.mlflow:
        import mlflow  # noqa: PLC0415

        mlflow.set_experiment("indexing-bench")
        with mlflow.start_run(run_name=f"{args.profile}-{args.video.stem}"):
            mlflow.log_params(
                {
                    "profile": args.profile,
                    "visual_fps": settings.visual_fps,
                    "fake_models": settings.fake_models,
                    "video": args.video.name,
                }
            )
            mlflow.log_metrics({k: v for k, v in report.items() if isinstance(v, (int, float))})
            for stage, seconds in report["stage_seconds"].items():
                mlflow.log_metric(f"stage_seconds.{stage}", seconds)
    return 0 if result.status.value == "succeeded" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", type=Path, default=None, help="required without --stage")
    ap.add_argument("--profile", choices=["cpu", "gpu", "gpu-small"], default="cpu")
    ap.add_argument("--visual-fps", type=float, default=None)
    ap.add_argument("--stage", choices=["visual_embed"], default=None)
    ap.add_argument("--runtime", default="torch,onnx", help="with --stage: torch,onnx")
    ap.add_argument("--n-frames", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2, help="with --stage: best of N passes")
    ap.add_argument("--out", type=Path, default=None, help="write result JSON to file")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)
    return bench_visual_embed(args) if args.stage else bench_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
