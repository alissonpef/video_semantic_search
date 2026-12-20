"""Golden set search over HTTP against the running API (same path as ``eval_golden.py``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from ctrlf.eval.golden import GoldenQuery
from ctrlf.eval.metrics import RankedHit

Searcher = Callable[[GoldenQuery], list[RankedHit]]

API_COMMAND_HINT = "docker compose up -d   # API at http://localhost:8000 with golden set indexed"


def video_map(client: httpx.Client) -> dict[str, str]:
    """``video_id -> video_key`` (the manifest key is stored in the title)."""
    res = client.get("/videos", params={"status": "ready"})
    res.raise_for_status()
    return {v["id"]: v["title"] for v in res.json() if v["title"]}


def missing_videos(id_to_key: Mapping[str, str], queries: Sequence[GoldenQuery]) -> list[str]:
    return sorted({r.video_key for q in queries for r in q.relevant} - set(id_to_key.values()))


def http_searcher(
    client: httpx.Client,
    id_to_key: Mapping[str, str],
    mode: str,
    weights: Mapping[str, float] | None = None,
    top_k: int = 10,
) -> Searcher:
    def search(q: GoldenQuery) -> list[RankedHit]:
        body: dict[str, Any] = {"query": q.query, "mode": mode, "top_k": top_k}
        if weights is not None:
            body["weights"] = dict(weights)
        res = client.post("/search", json=body)
        res.raise_for_status()
        return [
            RankedHit(id_to_key.get(h["video_id"], h["video_id"]), h["t_best"])
            for h in res.json()["hits"]
        ]

    return search
