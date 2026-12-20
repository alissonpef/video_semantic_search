"""Golden set validator (``python -m ctrlf.eval.validate GOLDEN.jsonl --videos CSV``)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from ctrlf.cli_output import write_message
from ctrlf.eval.golden import GoldenQuery, VideoEntry, iter_queries, read_videos

# Minimum composition from section 3.3 (60 queries).
MIN_COMPOSITION = {"visual_pt": 25, "visual_en": 10, "speech_pt": 15, "mixed_pt": 10}


def _bucket(q: GoldenQuery) -> str:
    return f"{q.type}_{q.lang}"


def _validate_queries(
    golden: Path,
    items: list[tuple[int, GoldenQuery | ValidationError | ValueError]],
    duration: dict[str, float],
    errors: list[str],
) -> list[GoldenQuery]:
    queries: list[GoldenQuery] = []
    seen: set[str] = set()
    for lineno, item in items:
        if not isinstance(item, GoldenQuery):
            errors.append(f"{golden.name}:{lineno}: {_short(item)}")
            continue
        if item.qid in seen:
            errors.append(f"{golden.name}:{lineno}: duplicate qid {item.qid!r}")
        seen.add(item.qid)
        for interval in item.relevant:
            total = duration.get(interval.video_key)
            if total is None:
                errors.append(
                    f"{golden.name}:{lineno}: nonexistent video_key {interval.video_key!r}"
                )
            elif interval.end > total:
                errors.append(
                    f"{golden.name}:{lineno}: end={interval.end} exceeds duration_s={total}"
                    f" for {interval.video_key}"
                )
        queries.append(item)
    return queries


def validate(
    golden: Path,
    videos_csv: Path,
    *,
    min_queries: int = 60,
    min_videos: int = 15,
    check_composition: bool = True,
) -> tuple[list[str], int, int]:
    """Return ``(errors, n_queries, n_videos)``."""
    errors: list[str] = []
    try:
        videos = read_videos(videos_csv)
    except (ValueError, ValidationError, OSError) as exc:
        return [f"{videos_csv}: {exc}"], 0, 0

    duration: dict[str, float] = {}
    for v in videos:
        if v.video_key in duration:
            errors.append(f"{videos_csv.name}: duplicate video_key {v.video_key!r}")
        duration[v.video_key] = v.duration_s
    _check_ref_paths(videos, errors)

    try:
        items = list(iter_queries(golden))
    except (OSError, UnicodeDecodeError) as exc:
        return [*errors, f"{golden}: {exc}"], 0, len(videos)

    queries = _validate_queries(golden, items, duration, errors)
    if len(queries) < min_queries:
        errors.append(f"minimum {min_queries} queries required, found {len(queries)}")
    if len(videos) < min_videos:
        errors.append(f"minimum {min_videos} videos required, found {len(videos)}")
    if check_composition:
        errors.extend(_composition_errors(queries))
    return errors, len(queries), len(videos)


def _check_ref_paths(videos: list[VideoEntry], errors: list[str]) -> None:
    for v in videos:
        if v.source in {"own", "upload"} and (
            Path(v.ref).is_absolute() or ".." in Path(v.ref).parts
        ):
            errors.append(f"{v.video_key}: ref must be a path relative to data/raw/ (no '..')")


def _composition_errors(queries: list[GoldenQuery]) -> list[str]:
    counts = Counter(_bucket(q) for q in queries)
    errors = [
        f"composition: {name} has {counts[name]}, minimum {minimum}"
        for name, minimum in MIN_COMPOSITION.items()
        if counts[name] < minimum
    ]
    pt_visual = {q.qid for q in queries if q.type == "visual" and q.lang == "pt"}
    parallel = sum(
        1
        for q in queries
        if q.type == "visual" and q.lang == "en" and _has_pt_twin(q, queries, pt_visual)
    )
    if parallel < MIN_COMPOSITION["visual_en"]:
        errors.append(
            f"composition: {parallel} EN queries with GT identical to a PT query;"
            f" minimum {MIN_COMPOSITION['visual_en']}"
        )
    return errors


def _has_pt_twin(en: GoldenQuery, queries: list[GoldenQuery], pt_visual: set[str]) -> bool:
    key = sorted((i.video_key, i.start, i.end) for i in en.relevant)
    return any(
        q.qid in pt_visual and sorted((i.video_key, i.start, i.end) for i in q.relevant) == key
        for q in queries
    )


def _short(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    return str(exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--min-queries", type=int, default=60)
    parser.add_argument("--min-videos", type=int, default=15)
    parser.add_argument("--no-composition", action="store_true")
    args = parser.parse_args(argv)
    errors, n_queries, n_videos = validate(
        args.golden,
        args.videos,
        min_queries=args.min_queries,
        min_videos=args.min_videos,
        check_composition=not args.no_composition,
    )
    if errors:
        for err in errors:
            write_message(f"ERROR: {err}", file=sys.stderr)
        write_message(f"FAILED: {n_queries} queries, {n_videos} videos, {len(errors)} errors")
        return 1
    write_message(f"OK: {n_queries} queries, {n_videos} videos, 0 errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
