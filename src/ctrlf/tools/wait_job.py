"""Wait for a service job to finish."""

from __future__ import annotations

import argparse
import sys
import time
from urllib.parse import quote

import httpx

from ctrlf.cli_output import write_message
from ctrlf.config import Settings


def main(argv: list[str] | None = None) -> int:
    """Return 0 on success, 1 on job failure, or 2 on timeout."""
    parser = argparse.ArgumentParser(prog="ctrlf jobs wait", description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--api", default=Settings().ctrlf_api_url)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    deadline = time.monotonic() + args.timeout
    with httpx.Client(base_url=args.api) as client:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                response = client.get(
                    f"/jobs/{quote(args.job_id, safe='')}", timeout=min(5, remaining)
                )
                response.raise_for_status()
                status = response.json().get("status")
            except (httpx.HTTPError, ValueError):
                status = None
            if status == "succeeded":
                write_message(f"Job {args.job_id}: succeeded")
                return 0
            if status in {"failed", "cancelled"}:
                write_message(f"Job {args.job_id}: {status}", file=sys.stderr)
                return 1
            time.sleep(min(1, max(0, deadline - time.monotonic())))
    write_message(f"Job {args.job_id}: timed out after {args.timeout:g}s", file=sys.stderr)
    return 2
