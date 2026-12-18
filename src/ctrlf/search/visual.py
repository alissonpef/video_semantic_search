"""Recuperação visual: texto → frames (SigLIP 2, PRD 5.11 item 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ctrlf.embed.base import VisualTextEmbedder
from ctrlf.index.chroma_store import ChromaStore

VISUAL_N_RESULTS = 200


@dataclass(frozen=True)
class VisualItem:
    video_id: str
    t_sec: float
    sim: float
    frame_id: str


def retrieve_visual(
    store: ChromaStore,
    embedder: VisualTextEmbedder,
    query: str,
    video_ids: Sequence[str] | None = None,
    n: int = VISUAL_N_RESULTS,
) -> list[VisualItem]:
    q = embedder.embed_text([query.lower()])[0]
    return [
        VisualItem(h.metadata["video_id"], float(h.metadata["t_sec"]), h.similarity, h.id)
        for h in store.query_visual(q, n=n, video_ids=video_ids)
    ]
