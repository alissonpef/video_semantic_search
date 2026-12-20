"""Download Pexels videos from the golden set manifest and verify SHA-256 checksums.

Usage: ``PEXELS_API_KEY=... python -m ctrlf.tools.download_pexels
--manifest configs/eval/golden/videos.csv --out data/raw --verify``.
The repository does NOT redistribute videos: only the manifest with IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.golden import VideoEntry, read_videos

# Official docs: video endpoints live under /v1/videos/; /videos/ paths are deprecated.
API_VIDEO_URL = "https://api.pexels.com/v1/videos/videos/{id}"
RATE_LIMIT_PER_HOUR = 200  # Pexels: 200 req/h and 20,000 req/month
SAFETY_MARGIN = 10
CHUNK = 1 << 20
TARGET_HEIGHT = 720

log = logging.getLogger("download_pexels")


class RateLimiter:
    """1 h sliding window over API calls (CDN downloads do not count)."""

    def __init__(
        self,
        per_hour: int = RATE_LIMIT_PER_HOUR - SAFETY_MARGIN,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_hour, self.clock, self.sleep = per_hour, clock, sleep
        self.calls: deque[float] = deque()

    def wait(self) -> None:
        now = self.clock()
        hour_s = 3600
        while self.calls and now - self.calls[0] >= hour_s:
            self.calls.popleft()
        if len(self.calls) >= self.per_hour:
            delay = hour_s - (now - self.calls[0])
            log.warning("rate limit of %d req/h reached; waiting %.0f s", self.per_hour, delay)
            self.sleep(max(delay, 0))
        self.calls.append(self.clock())


def _short_side(f: dict[str, Any]) -> int:
    sides = [s for s in (f.get("width"), f.get("height")) if isinstance(s, int) and s > 0]
    return min(sides) if sides else 0


def pick_file(video_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the MP4 whose shorter side is closest to 720 px (works for vertical videos).

    Entries with ``quality == "hls"`` (.m3u8 playlist labeled as ``video/mp4``, no dimensions) and
    entries without dimensions are ignored.
    """
    mp4s = [
        f
        for f in video_files
        if f.get("file_type") == "video/mp4"
        and f.get("link")
        and f.get("quality") != "hls"
        and _short_side(f) > 0
    ]
    if not mp4s:
        raise ValueError("Pexels response contained no video/mp4 files with dimensions")
    return min(mp4s, key=lambda f: abs(_short_side(f) - TARGET_HEIGHT))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(
    client: httpx.Client, limiter: RateLimiter, entry: VideoEntry, dest: Path, api_key: str
) -> None:
    limiter.wait()
    meta = client.get(
        API_VIDEO_URL.format(id=entry.ref), headers={"Authorization": api_key}, timeout=30
    )
    http_unauthorized = 401
    http_too_many = 429
    if meta.status_code == http_unauthorized:
        raise PermissionError("PEXELS_API_KEY invalid or missing (HTTP 401)")
    if meta.status_code == http_too_many:
        raise RuntimeError("Pexels returned 429: rate limit exceeded; try again later")
    meta.raise_for_status()
    chosen = pick_file(meta.json().get("video_files", []))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with client.stream("GET", chosen["link"], timeout=120, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for block in resp.iter_bytes(CHUNK):
                fh.write(block)
    tmp.replace(dest)


def local_path(entry: VideoEntry, out: Path) -> Path:
    return out / f"{entry.video_key}.mp4" if entry.source == "pexels" else out / entry.ref


def _verify_entry(entry: VideoEntry, dest: Path, *, verify: bool) -> str | None:
    actual = sha256_of(dest)
    if not verify:
        # Without --verify: print the hash to populate the manifest sha256 column.
        write_message(f"{entry.video_key} sha256={actual}")
        return None
    if not entry.sha256:
        return f"empty sha256 in manifest (computed: {actual})"
    if actual != entry.sha256:
        return f"sha256 mismatch (manifest {entry.sha256[:12]}…, file {actual[:12]}…)"
    return None


def _ensure_downloaded(
    entry: VideoEntry,
    dest: Path,
    api_key: str | None,
    limiter: RateLimiter,
    client_box: list[httpx.Client | None],
) -> str | None:
    if dest.exists():
        return None
    if entry.source != "pexels":
        return f"local file missing at {dest}"
    if not api_key:
        return "set PEXELS_API_KEY to download"
    http_client = client_box[0]
    if http_client is None:
        http_client = httpx.Client()
        client_box[0] = http_client
    try:
        download_one(http_client, limiter, entry, dest, api_key)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        return f"download failed ({exc})"
    return None


def run(
    manifest: Path,
    out: Path,
    *,
    verify: bool,
    api_key: str | None,
    client: httpx.Client | None = None,
) -> int:
    try:
        entries = read_videos(manifest)
    except (OSError, ValueError) as exc:  # ValidationError subclasses ValueError
        write_message(f"ERROR: invalid manifest {manifest}: {exc}", file=sys.stderr)
        return 1
    if not entries:
        write_message(f"ERROR: manifest {manifest} has no videos", file=sys.stderr)
        return 1
    limiter = RateLimiter()
    failures: dict[str, str] = {}
    client_box: list[httpx.Client | None] = [client]
    try:
        for entry in entries:
            dest = local_path(entry, out)
            err = _ensure_downloaded(entry, dest, api_key, limiter, client_box)
            if err is None:
                err = _verify_entry(entry, dest, verify=verify)
            if err is not None:
                failures[entry.video_key] = err
    finally:
        if client is None and client_box[0] is not None:
            client_box[0].close()
    ok = len(entries) - len(failures)
    for key, reason in failures.items():
        write_message(f"ERROR: {key}: {reason}", file=sys.stderr)
    if failures:
        write_message(f"failed: {ok}/{len(entries)} ok")
    elif verify:
        write_message(f"verified {ok}/{len(entries)} sha256 OK")
    else:
        write_message(f"downloaded {ok}/{len(entries)} (without --verify: hashes not checked)")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--verify", action="store_true", help="verify manifest sha256 checksums")
    args = parser.parse_args(argv)
    return run(
        args.manifest,
        args.out,
        verify=args.verify,
        api_key=Settings().pexels_api_key.get_secret_value(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
