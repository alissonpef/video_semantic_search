"""Serviço de busca: recupera por modalidade, funde por RRF e pós-processa (PRD 5.11)."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from functools import cache
from typing import Any

from ctrlf.config import Settings
from ctrlf.db.repo import MediaRepo, VideoRepo
from ctrlf.db.repo_tracks import TrackRepo
from ctrlf.db.sqlite import connect
from ctrlf.embed.base import SpeechEmbedder, VisualTextEmbedder
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.schemas.primitives import Modality
from ctrlf.schemas.search import FusionWeights, SearchHit, SearchMode, SearchRequest, SearchResponse
from ctrlf.search.fusion import (
    Bucket,
    Candidate,
    bucket_of,
    dense_ranks,
    rrf_fuse,
    temporal_nms,
    window_around,
)
from ctrlf.search.speech import (
    SpeechItem,
    refine_to_segment,
    retrieve_speech_bm25,
    retrieve_speech_sem,
)
from ctrlf.search.visual import VisualItem, retrieve_visual

log = logging.getLogger(__name__)

MODALITY_TIMEOUT_S = 2.0
_HAS_WORD = re.compile(r"\w", re.UNICODE)
SNIPPET_MAX_CHARS = 300
MODES: dict[SearchMode, tuple[Modality, ...]] = {
    SearchMode.VISUAL: (Modality.VISUAL,),
    SearchMode.SPEECH: (Modality.SPEECH_SEM, Modality.SPEECH_BM25),
    SearchMode.HYBRID: (Modality.VISUAL, Modality.SPEECH_SEM, Modality.SPEECH_BM25),
}
DEBUG_KEY = {
    Modality.VISUAL: "rank_vis",
    Modality.SPEECH_SEM: "rank_sem",
    Modality.SPEECH_BM25: "rank_bm25",
}


@dataclass
class _Bucketed:
    """Resultado de uma modalidade já agrupado em buckets: ordem + melhor item por bucket."""

    order: list[Bucket]
    best: dict[Bucket, Any]


def _bucketize(items: Sequence[Any], t_of: Callable[[Any], float], width_s: float) -> _Bucketed:
    order: list[Bucket] = []
    best: dict[Bucket, Any] = {}
    for item in items:
        key = bucket_of(item.video_id, t_of(item), width_s)
        order.append(key)
        best.setdefault(key, item)  # a lista já vem do melhor para o pior
    return _Bucketed(order, best)


class _SearchMedia:
    """Reuse metadata reads for candidates from the same video during one search."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        media = MediaRepo(connection)
        self.scenes = cache(media.scenes)
        self.transcript = cache(media.transcript)
        self.video = cache(VideoRepo(connection).get)
        self.nearest_frame = media.nearest_frame


class SearchService:
    def __init__(
        self,
        settings: Settings,
        store: ChromaStore,
        visual_text: VisualTextEmbedder,
        speech: SpeechEmbedder,
        *,
        modality_timeout_s: float = MODALITY_TIMEOUT_S,
    ) -> None:
        self.settings = settings
        self.store = store
        self.visual_text = visual_text
        self.speech = speech
        self.timeout_s = modality_timeout_s
        self._pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="search")

    # ---------- recuperação (cada modalidade roda em thread, com prazo) ----------
    def _retrieve(self, req: SearchRequest, modalities: tuple[Modality, ...]):  # type: ignore[no-untyped-def]
        if not (self.settings.sqlite_path is not None):
            raise ValueError("SQLite path must be configured")
        ids = req.video_ids

        def bm25() -> list[SpeechItem]:
            conn = connect(self.settings.sqlite_path)  # type: ignore[arg-type]
            try:
                return retrieve_speech_bm25(conn, req.query, ids)
            finally:
                conn.close()

        jobs: dict[Modality, Callable[[], Any]] = {
            Modality.VISUAL: lambda: retrieve_visual(self.store, self.visual_text, req.query, ids),
            Modality.SPEECH_SEM: lambda: retrieve_speech_sem(
                self.store, self.speech, req.query, ids
            ),
            Modality.SPEECH_BM25: bm25,
        }
        futures = {m: self._pool.submit(jobs[m]) for m in modalities}
        results: dict[Modality, list[Any]] = {}
        degraded: list[str] = []
        deadline = time.monotonic() + self.timeout_s
        for modality, future in futures.items():
            try:
                results[modality] = future.result(timeout=max(deadline - time.monotonic(), 0.0))
            except FutureTimeout:
                future.cancel()
                degraded.append(f"{modality.value}: timeout")
            except Exception as exc:  # noqa: BLE001 - busca degrada por modalidade
                log.warning("modalidade %s falhou: %s", modality.value, exc)
                degraded.append(f"{modality.value}: {type(exc).__name__}")
        return results, degraded

    # ---------- API pública ----------
    def search(self, req: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        s = self.settings
        if not _HAS_WORD.search(
            req.query
        ):  # sem termos: a busca vetorial devolveria vizinhos aleatórios
            return SearchResponse(query=req.query, mode=req.mode, hits=[], latency_ms=0.0)
        modalities = MODES[req.mode]
        results, degraded = self._retrieve(req, modalities)
        results = self._drop_missing_videos(results)
        width = s.fusion_bucket_s
        w = req.weights or FusionWeights(
            visual=s.fusion_w_visual,
            speech_sem=s.fusion_w_speech_sem,
            speech_bm25=s.fusion_w_speech_bm25,
        )
        weight_of = {
            Modality.VISUAL: w.visual,
            Modality.SPEECH_SEM: w.speech_sem,
            Modality.SPEECH_BM25: w.speech_bm25,
        }
        t_of = {
            Modality.VISUAL: lambda i: i.t_sec,
            Modality.SPEECH_SEM: lambda i: i.t_start,
            Modality.SPEECH_BM25: lambda i: i.t_start,
        }
        bucketed = {m: _bucketize(items, t_of[m], width) for m, items in results.items()}

        fused = rrf_fuse(
            {m.value: b.order for m, b in bucketed.items()},
            {m.value: weight_of[m] for m in bucketed},
            k=s.rrf_k,
        )
        ranks = {m: dense_ranks(b.order) for m, b in bucketed.items()}
        conn = connect(s.sqlite_path)  # type: ignore[arg-type]
        try:
            media = _SearchMedia(conn)
            candidates = [
                self._candidate(key, score, bucketed, ranks, media, req.query)
                for key, score in fused
            ]
            kept = temporal_nms(candidates, s.temporal_nms_s)
            if req.object_classes:  # v1 (RF-25): só trechos com track de alguma das classes
                hits = self._hits_with_objects(kept, bucketed, media, req)
            else:
                hits = [
                    self._to_hit(rank, c, bucketed, media, req.debug)
                    for rank, c in enumerate(kept[: req.top_k], 1)
                ]
        finally:
            conn.close()
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            hits=hits,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            degraded=degraded,
        )

    # ---------- pós-processamento ----------
    def _drop_missing_videos(self, results: dict[Modality, list[Any]]) -> dict[Modality, list[Any]]:
        """Descarta itens de vídeos sem linha em ``videos`` (ex.: excluídos no meio da
        indexação) antes da fusão, para que não ocupem ranks nem virem hits fantasmas."""
        ids = {item.video_id for items in results.values() for item in items}
        if not ids:
            return results
        conn = connect(self.settings.sqlite_path)  # type: ignore[arg-type]
        try:
            existing = VideoRepo(conn).existing_ids(ids)
        finally:
            conn.close()
        return {m: [i for i in items if i.video_id in existing] for m, items in results.items()}

    @staticmethod
    def _candidate(  # noqa: PLR0913, PLR0917
        key: Bucket,
        score: float,
        bucketed: dict[Modality, _Bucketed],
        ranks: dict[Modality, dict[Bucket, int]],
        media: _SearchMedia,
        query: str,
    ) -> Candidate:
        present = [m for m in bucketed if key in bucketed[m].best]
        visual: VisualItem | None = (
            bucketed[Modality.VISUAL].best.get(key) if Modality.VISUAL in bucketed else None
        )
        if visual is not None:
            t_best = visual.t_sec
        elif Modality.SPEECH_BM25 in present:  # segmento curto: já é preciso
            t_best = bucketed[Modality.SPEECH_BM25].best[key].t_start
        else:  # janela semântica de ~30 s: refina para o segmento mais parecido com a consulta
            window: SpeechItem = bucketed[Modality.SPEECH_SEM].best[key]
            inside = [
                (r["t_start"], r["t_end"], r["text"])
                for r in media.transcript(key[0])
                if window.t_start <= r["t_start"] < window.t_end
            ]
            t_best = refine_to_segment(inside, query, window.t_start)
        debug: dict[str, float | int] = {DEBUG_KEY[m]: ranks[m][key] for m in present}
        if visual is not None:
            debug["sim_vis"] = round(visual.sim, 6)
        return Candidate(
            bucket=key,
            score=score,
            t_best=t_best,
            modalities=[m.value for m in present],
            debug=debug,
        )

    def _to_hit(
        self,
        rank: int,
        cand: Candidate,
        bucketed: dict[Modality, _Bucketed],
        media: _SearchMedia,
        debug: bool,
    ) -> SearchHit:
        video_id = cand.video_id
        video = media.video(video_id)
        scene = next(
            (
                (r["t_start"], r["t_end"])
                for r in media.scenes(video_id)
                if r["t_start"] <= cand.t_best < r["t_end"] or r["t_end"] == cand.t_best
            ),
            None,
        )
        t_start, t_end = window_around(cand.t_best, scene)
        visual = bucketed.get(Modality.VISUAL)
        frame_id = (
            visual.best[cand.bucket].frame_id if visual and cand.bucket in visual.best else None
        )
        if frame_id is None:
            near = media.nearest_frame(video_id, cand.t_best)
            frame_id = near["id"] if near else None
        return SearchHit(
            rank=rank,
            video_id=video_id,
            video_title=video["title"] if video else None,
            t_start=t_start,
            t_end=t_end,
            t_best=cand.t_best,
            score=cand.score,
            modalities=[Modality(m) for m in cand.modalities],
            thumbnail_url=f"/frames/{frame_id}.jpg" if frame_id else None,
            transcript_snippet=self._snippet(cand, bucketed),
            debug=cand.debug if debug else None,
        )

    @staticmethod
    def _snippet(cand: Candidate, bucketed: dict[Modality, _Bucketed]) -> str | None:
        for modality in (Modality.SPEECH_BM25, Modality.SPEECH_SEM):  # BM25 é um segmento curto
            b = bucketed.get(modality)
            if b and cand.bucket in b.best and b.best[cand.bucket].text:
                return str(b.best[cand.bucket].text[:SNIPPET_MAX_CHARS])
        return None

    def _hits_with_objects(
        self,
        kept: list[Candidate],
        bucketed: dict[Modality, _Bucketed],
        media: _SearchMedia,
        req: SearchRequest,
    ) -> list[SearchHit]:
        """Mantém os hits cuja janela ``[t_start, t_end]`` intersecta um track de alguma das
        ``object_classes`` (PRD 5.11) e completa o ``top_k`` com os candidatos seguintes."""
        if not (req.object_classes):
            raise ValueError("Object filters must be configured")
        windows = TrackRepo(media.connection).windows_by_video(
            {c.video_id for c in kept}, req.object_classes
        )
        hits: list[SearchHit] = []
        for cand in kept:
            if len(hits) == req.top_k:
                break
            if cand.video_id not in windows:
                continue
            hit = self._to_hit(len(hits) + 1, cand, bucketed, media, req.debug)
            if any(s <= hit.t_end and hit.t_start <= e for s, e in windows[cand.video_id]):
                hits.append(hit)
        return hits
