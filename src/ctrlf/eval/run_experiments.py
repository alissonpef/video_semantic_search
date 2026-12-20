"""Phase 2 experiments E4-E10 (PRD 6.3, item 2.8). One subcommand per experiment.

    uv run ctrlf eval experiment e8 --golden configs/eval/golden/golden_v1.jsonl --mlflow
    uv run ctrlf eval experiment e4 --raw-dir data/raw --mlflow
    uv run ctrlf eval experiment e7 --audio data/raw/x.mp4 \
        --ref data/eval/asr_ref_ptbr.txt

Where each experiment runs:
  e4, e5, e6  in-process: reindex the golden library (data/raw) in an isolated directory
  e8, e9      over HTTP against the running API (--api), with the golden set already indexed
  e7          in-process (faster-whisper) on a 5 min PT-BR clip + manual transcript
  e10         in-process (SigLIP) on the QVHighlights subset (= ctrlf.eval.eval_qvh)

Each writes eval/results/<exp>.json and, with --mlflow, a run in the section 6.7 experiment.
If anything only the user can provide is missing (golden, videos, GPU, ONNX, API), exits with
code 2 and prints the ready-to-run command. No experiment modifies Settings/defaults: E8 only
PRINTS its recommendation.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

from ctrlf.cli_output import write_message
from ctrlf.config import Settings

ROOT = Path.cwd()
log = logging.getLogger("run_experiments")


def _golden(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.golden import load_queries  # noqa: PLC0415

    if not args.golden.exists() or not (queries := load_queries(args.golden)):
        raise ExperimentUnavailable(
            f"golden set is empty or missing: {args.golden} (see docs/guides/evaluation.md)"
        )
    return queries


def _library(args: argparse.Namespace, command: str):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.experiments.lab import library  # noqa: PLC0415
    from ctrlf.eval.golden import read_videos  # noqa: PLC0415

    try:
        return library(read_videos(args.videos), args.raw_dir)
    except FileNotFoundError as exc:
        raise ExperimentUnavailable(
            f"golden videos missing in {args.raw_dir}: {exc}", command
        ) from exc


def _work_dir(args: argparse.Namespace) -> Path:
    base = args.work_dir or ROOT / "data" / "experiments"
    return base / f"{args.exp}-{int(time.time())}"


def _settings() -> Settings:
    return Settings()


# ---------- runners ----------
def run_e4(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.experiments.visual_ablations import E4_COMMAND, run_e4  # noqa: PLC0415

    queries, videos, settings = _golden(args), _library(args, E4_COMMAND), _settings()
    revision = args.alt_revision
    if not revision:
        if settings.fake_models:
            revision = "fake"
        else:
            try:
                from huggingface_hub import HfApi  # noqa: PLC0415

                revision = HfApi().model_info(args.alt_model).sha or ""
            except Exception as exc:
                raise ExperimentUnavailable(
                    f"could not pin revision for {args.alt_model} ({exc}); pass "
                    "--alt-revision <sha>",
                    E4_COMMAND,
                ) from exc
    variants = {
        "siglip2-base-patch16-224": {},
        args.alt_model.split("/")[-1]: {"hf_id": args.alt_model, "revision": revision},
    }
    return run_e4(settings, videos, queries, args.work, variants=variants)


def run_e5(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.visual_ablations import E5_COMMAND, run_e5  # noqa: PLC0415

    queries, videos = _golden(args), _library(args, E5_COMMAND)
    return run_e5(_settings(), videos, queries, args.work)


def run_e6(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.e6_onnx import E6_COMMAND, N_FRAMES, read_frames, run_e6  # noqa: PLC0415
    from ctrlf.eval.golden import read_videos  # noqa: PLC0415

    queries, videos = _golden(args), _library(args, E6_COMMAND)
    durations = [e.duration_s for e in read_videos(args.videos)]
    frames = read_frames(videos, durations, N_FRAMES)
    return run_e6(
        _settings(),
        frames,
        queries,
        args.work,
        videos=None if args.skip_recall else videos,
        detect=args.detector,
    )


def run_e7(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.e7_asr import E7_COMMAND, run_e7  # noqa: PLC0415
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415

    if args.audio is None or args.ref is None or not args.ref.exists():
        raise ExperimentUnavailable("missing --audio and/or --ref (manual transcript)", E7_COMMAND)
    return run_e7(args.audio, args.ref.read_text(encoding="utf-8-sig"), vtt=args.vtt)


def _client(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    import httpx  # noqa: PLC0415

    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.experiments.http import API_COMMAND_HINT  # noqa: PLC0415

    client = httpx.Client(base_url=args.api, timeout=120)
    try:
        client.get("/health").raise_for_status()
    except httpx.HTTPError as exc:
        client.close()
        raise ExperimentUnavailable(
            f"API unreachable at {args.api}: {exc}", API_COMMAND_HINT
        ) from exc
    return client


def run_e8(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.e8_weights import evaluator_from_searcher, run_e8  # noqa: PLC0415
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.experiments.http import http_searcher, missing_videos, video_map  # noqa: PLC0415

    queries = _golden(args)
    with _client(args) as client:
        id_to_key = video_map(client)
        if missing := missing_videos(id_to_key, queries):
            raise ExperimentUnavailable(f"golden videos not indexed: {missing}")
        evaluator = evaluator_from_searcher(
            lambda w: http_searcher(client, id_to_key, "hybrid", w, args.top_k)
        )
        result, _ = run_e8(queries, evaluator, {"golden": args.golden.name, "top_k": args.top_k})
    return result


def run_e9(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.eval.experiments.e9_identify import load_crops, run_e9  # noqa: PLC0415

    crops = load_crops(args.crops)
    with _client(args) as client:
        return run_e9(
            client,
            crops,
            [p.strip() for p in args.providers.split(",") if p.strip()],
            allow_gemini=args.allow_gemini,
            vlm_model_tag=args.vlm_model_tag,
        )


def run_e10(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from ctrlf.config import models_for_profile  # noqa: PLC0415
    from ctrlf.embed import get_image_embedder, get_visual_text_embedder  # noqa: PLC0415
    from ctrlf.eval.experiments.e10_qvh import E10_COMMAND, run_e10  # noqa: PLC0415
    from ctrlf.eval.experiments.harness import ExperimentUnavailable  # noqa: PLC0415
    from ctrlf.eval.qvh import LocalVideoFrames  # noqa: PLC0415

    if not args.videos_dir.is_dir():
        raise ExperimentUnavailable(
            f"missing QVHighlights videos directory: {args.videos_dir}", E10_COMMAND
        )
    s = _settings()
    model = (
        "fake" if s.fake_models else models_for_profile(s.profile, s.models_yaml)["visual"]["hf_id"]
    )
    return run_e10(
        args.annotations,
        args.ids,
        LocalVideoFrames(args.videos_dir),
        get_image_embedder(s),
        get_visual_text_embedder(s),
        args.out_dir,
        model=model,
    )


RUNNERS = {
    "e4": run_e4,
    "e5": run_e5,
    "e6": run_e6,
    "e7": run_e7,
    "e8": run_e8,
    "e9": run_e9,
    "e10": run_e10,
}
IN_PROCESS_LAB = {"e4", "e5", "e6"}


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--golden", type=Path, default=ROOT / "configs/eval/golden/golden_v1.jsonl")
    common.add_argument("--videos", type=Path, default=ROOT / "configs/eval/golden/videos.csv")
    common.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    common.add_argument("--api", default=Settings().ctrlf_api_url)
    common.add_argument("--top-k", type=int, default=10)
    common.add_argument("--out-dir", type=Path, default=ROOT / "eval/results")
    common.add_argument(
        "--work-dir", type=Path, default=None, help="base dir for libraries (E4-E6)"
    )
    common.add_argument("--keep", action="store_true", help="do not delete temporary library")
    common.add_argument("--mlflow", action="store_true")
    return common


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    common = _common_parser()
    sub = ap.add_subparsers(dest="exp", required=True)
    e4 = sub.add_parser("e4", parents=[common], help="SigLIP 2 vs SigLIP multilingual (visual)")
    e4.add_argument("--alt-model", default="google/siglip-base-patch16-256-multilingual")
    e4.add_argument("--alt-revision", default="", help="Hub sha (default: resolve latest)")
    sub.add_parser("e5", parents=[common], help="sampling: 0.5 fps / 1 fps / scenes / hybrid")
    e6 = sub.add_parser("e6", parents=[common], help="PyTorch vs ONNX Runtime")
    e6.add_argument("--skip-recall", action="store_true", help="parity and latency only")
    e6.add_argument("--detector", action="store_true", help="include RF-DETR-N latency")
    e7 = sub.add_parser("e7", parents=[common], help="WER: whisper small/turbo/captions")
    e7.add_argument("--audio", type=Path, default=None)
    e7.add_argument("--ref", type=Path, default=None, help="manual transcript (text)")
    e7.add_argument("--vtt", type=Path, default=None, help="manual YouTube captions (.vtt)")
    sub.add_parser("e8", parents=[common], help="RRF weight grid (tune/test)")
    e9 = sub.add_parser("e9", parents=[common], help="identify: zero-shot vs +VLM")
    e9.add_argument("--crops", type=Path, default=ROOT / "data/eval/crops_gt.jsonl")
    e9.add_argument("--providers", default="none,ollama")
    e9.add_argument("--vlm-model-tag", default="", help="e.g. qwen3-vl:2b (API OLLAMA_VLM_MODEL)")
    e9.add_argument("--allow-gemini", action="store_true")
    e10 = sub.add_parser("e10", parents=[common], help="QVHighlights R1@0.5/0.7")
    e10.add_argument("--ids", type=Path, default=ROOT / "configs/eval/qvh/val_subset_ids.txt")
    e10.add_argument(
        "--annotations", type=Path, default=ROOT / "data/qvh/highlight_val_release.jsonl"
    )
    e10.add_argument("--videos-dir", type=Path, default=ROOT / "data/qvh/videos")
    return ap


def main(argv: list[str] | None = None) -> int:
    from ctrlf.eval.experiments.harness import ExperimentUnavailable, log_mlflow, write_result  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.work = _work_dir(args)
    try:
        result = RUNNERS[args.exp](args)
    except ExperimentUnavailable as exc:
        write_message(f"{args.exp}: unavailable — {exc}", file=sys.stderr)
        return 2
    finally:
        if args.exp in IN_PROCESS_LAB and not args.keep:
            shutil.rmtree(args.work, ignore_errors=True)
    path = write_result(result, args.out_dir)
    write_message(json.dumps(result.metrics, indent=2, ensure_ascii=False))
    if "recommendation" in result.details:
        write_message("\n" + result.details["recommendation"])
    if result.params.get("fake_models"):
        write_message("\nWARNING: CTRLF_FAKE_MODELS=1 — fake metrics do not measure quality.")
    write_message(f"\nresult: {path}")
    if args.mlflow:
        log_mlflow(result, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
