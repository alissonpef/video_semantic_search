"""Similar scenes (RF-22): scene containing ``t`` → embedding in ``scenes__*`` → top-K scenes."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from ctrlf.db.repo import MediaRepo, VideoRepo
from ctrlf.errors import AppError
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.schemas.primitives import ErrorCode, scene_id
from ctrlf.schemas.similar import SimilarHit, SimilarRequest, SimilarResponse

log = logging.getLogger(__name__)
END_TOLERANCE_S = 0.05  # t at the exact end of the video belongs to the last scene


def scene_at(scenes: list[sqlite3.Row], t: float) -> sqlite3.Row | None:
    """Scene with ``t_start <= t < t_end`` (the last scene also accepts ``t == t_end``)."""
    for scene in scenes:
        if scene["t_start"] <= t < scene["t_end"]:
            return scene
    if scenes and scenes[-1]["t_start"] <= t <= scenes[-1]["t_end"] + END_TOLERANCE_S:
        return scenes[-1]
    return None


def _thumbnail(conn: sqlite3.Connection, video_id: str, keyframe_id: str, t_best: float) -> str:
    if keyframe_id:
        return f"/frames/{keyframe_id}.jpg"
    nearest = MediaRepo(conn).nearest_frame(video_id, t_best)
    return f"/frames/{nearest['id']}.jpg" if nearest else ""


def _hit(conn: sqlite3.Connection, meta: dict[str, Any], similarity: float) -> SimilarHit:
    video_id = str(meta["video_id"])
    t_best = float(meta.get("t_best", meta["t_start"]))
    return SimilarHit(
        video_id=video_id,
        scene_idx=int(meta["scene_idx"]),
        t_start=float(meta["t_start"]),
        t_end=float(meta["t_end"]),
        t_best=t_best,
        similarity=max(-1.0, min(1.0, similarity)),
        thumbnail_url=_thumbnail(conn, video_id, str(meta.get("keyframe_id") or ""), t_best),
    )


def find_similar(
    conn: sqlite3.Connection, store: ChromaStore, req: SimilarRequest
) -> SimilarResponse:
    if VideoRepo(conn).get(req.video_id) is None:
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            f"Video {req.video_id} not found.",
            hint="List available videos via GET /videos.",
        )
    scenes = MediaRepo(conn).scenes(req.video_id)
    scene = scene_at(scenes, req.t)
    query_id = scene_id(req.video_id, scene["idx"]) if scene is not None else None
    emb = store.get_embeddings(store.scenes_name, [query_id]) if query_id else None
    if scene is None or emb is None or len(emb) == 0:
        raise AppError(
            ErrorCode.VIDEO_NOT_FOUND,
            f"No indexed scene contains t={req.t:.2f} s in video {req.video_id}.",
            hint="Use a timestamp within the duration of an indexed video (status ready).",
        )
    query_meta = {
        "video_id": req.video_id,
        "scene_idx": scene["idx"],
        "t_start": scene["t_start"],
        "t_end": scene["t_end"],
        "keyframe_id": scene["keyframe_id"] or "",
    }
    # Excluding the same video removes at most len(scenes) results: request that many extra.
    extra = len(scenes) if req.exclude_same_video else 0
    raw = store.query_scenes(emb[0], n=req.top_k + extra)
    for h in raw:
        if h.id == query_id:
            query_meta = {**query_meta, **h.metadata}
    query_hit = _hit(conn, query_meta, 1.0)
    # Orphan embeddings (video deleted during indexing, Chroma out of sync) must not appear.
    alive = VideoRepo(conn).existing_ids(h.metadata["video_id"] for h in raw)
    hits = [
        _hit(conn, h.metadata, h.similarity)
        for h in raw
        if h.id != query_id
        and h.metadata["video_id"] in alive
        and not (req.exclude_same_video and h.metadata.get("video_id") == req.video_id)
    ]
    hits.sort(key=lambda h: -h.similarity)
    if not req.exclude_same_video:
        # The query scene has cosine 1 by definition: always place it first, even on floating-point
        # ties (identical scene in another video) or if approximate HNSW omits it.
        hits.insert(0, query_hit)
    return SimilarResponse(query_scene=query_hit, hits=hits[: req.top_k])
