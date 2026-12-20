"""Busca visual/fala/híbrida sobre a fixture indexada com modelos fake (RF-12, RF-13, RF-14)."""

from __future__ import annotations

import shutil
import sqlite3
import time

import pytest

from ctrlf.db.repo import VideoRepo
from ctrlf.embed import get_speech_embedder, get_visual_text_embedder
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Runtime
from ctrlf.schemas.primitives import Modality
from ctrlf.schemas.search import FusionWeights, SearchMode, SearchRequest
from ctrlf.search.service import SearchService
from tests.integration.conftest import enqueue

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


@pytest.fixture
def indexed(rt: Runtime, db: sqlite3.Connection) -> tuple[SearchService, str]:
    task, vid = enqueue(rt.settings, db)
    execute(rt, task, db)
    svc = SearchService(
        rt.settings,
        rt.store,
        get_visual_text_embedder(rt.settings),
        get_speech_embedder(rt.settings),
        # O prazo real (2 s) faz a 1ª consulta ao Chroma recém-criado "degradar" numa máquina
        # carregada e torna os testes de score intermitentes; o corte é testado à parte.
        modality_timeout_s=30.0,
    )
    return svc, vid


def req(query: str, mode: SearchMode = SearchMode.HYBRID, **kw: object) -> SearchRequest:
    return SearchRequest(query=query, mode=mode, **kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "lo", "hi"),
    [("vermelho", 0, 4), ("azul", 4, 8), ("verde", 8, 12), ("red", 0, 4), ("green", 8, 12)],
)
def test_visual_search_finds_the_right_scene(
    indexed: tuple[SearchService, str], query: str, lo: float, hi: float
) -> None:
    svc, vid = indexed
    res = svc.search(req(query, SearchMode.VISUAL, top_k=3))
    top = res.hits[0]
    assert lo <= top.t_best < hi and top.video_id == vid and top.rank == 1
    assert top.modalities == [Modality.VISUAL]
    assert top.thumbnail_url and top.thumbnail_url.startswith(f"/frames/{vid}_f")
    assert top.t_start <= top.t_best <= top.t_end and res.latency_ms > 0 and res.degraded == []


def test_hits_have_unique_timestamps_apart_by_nms(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    hits = svc.search(req("vermelho", SearchMode.VISUAL, top_k=10)).hits
    ts = [h.t_best for h in hits]
    assert all(abs(a - b) >= 15 for i, a in enumerate(ts) for b in ts[i + 1 :])
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_speech_search_bm25_and_semantic(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    res = svc.search(req("taxa de aprendizado", SearchMode.SPEECH, debug=True))
    top = res.hits[0]
    assert top.t_best == pytest.approx(4.0)  # segmento exato "A taxa de aprendizado..." (BM25)
    assert set(top.modalities) == {Modality.SPEECH_SEM, Modality.SPEECH_BM25}
    assert top.transcript_snippet and "taxa de aprendizado" in top.transcript_snippet
    assert top.debug is not None and top.debug["rank_bm25"] == 1 and "sim_vis" not in top.debug


def test_semantic_only_hit_is_refined_to_the_matching_segment(
    indexed: tuple[SearchService, str],
) -> None:
    svc, _ = indexed
    res = svc.search(req("overfitting", SearchMode.SPEECH, weights=FusionWeights(speech_bm25=0)))
    assert res.hits[0].t_best == pytest.approx(8.0)  # início do segmento que fala de overfitting


def test_hybrid_combines_modalities(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    res = svc.search(req("vermelho gradiente", SearchMode.HYBRID, debug=True))
    assert res.hits and any(len(h.modalities) > 1 for h in res.hits)
    mods = {m for h in res.hits for m in h.modalities}
    assert Modality.VISUAL in mods and Modality.SPEECH_BM25 in mods


def test_video_filter(indexed: tuple[SearchService, str]) -> None:
    svc, vid = indexed
    assert svc.search(req("vermelho", video_ids=[vid])).hits
    assert svc.search(req("vermelho", video_ids=["vid_nope"])).hits == []
    assert svc.search(req("vermelho", video_ids=[])).hits == []


def test_queries_without_terms_return_nothing(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    for mode in SearchMode:
        res = svc.search(req("???", mode))
        assert res.hits == [] and res.degraded == []


def test_unmatched_keywords_do_not_produce_bm25_hits(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    res = svc.search(req("zzzz", SearchMode.SPEECH))
    assert all(Modality.SPEECH_BM25 not in h.modalities for h in res.hits)


def test_a_failing_modality_degrades_instead_of_failing(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("chroma indisponível")

    svc.store.query_speech = boom  # type: ignore[method-assign]
    res = svc.search(req("vermelho taxa"))
    assert any(d.startswith("speech_sem") for d in res.degraded)
    assert res.hits  # visual e BM25 seguem


def test_slow_modality_is_cut_by_the_timeout(indexed: tuple[SearchService, str]) -> None:

    svc, _ = indexed
    svc.timeout_s = 0.2
    original = svc.store.query_visual

    def slow(*a: object, **k: object):  # type: ignore[no-untyped-def]
        time.sleep(1.0)
        return original(*a, **k)

    svc.store.query_visual = slow  # type: ignore[method-assign]
    res = svc.search(req("taxa de aprendizado"))
    assert "visual: timeout" in res.degraded
    assert res.hits and res.hits[0].t_best == pytest.approx(4.0)


def test_deleted_video_is_no_longer_returned(
    indexed: tuple[SearchService, str], db: sqlite3.Connection
) -> None:
    svc, vid = indexed
    svc.store.delete_video(vid)
    VideoRepo(db).delete(vid)
    assert svc.search(req("vermelho taxa")).hits == []


def test_orphan_embeddings_of_missing_videos_are_ignored(
    indexed: tuple[SearchService, str],
) -> None:
    """Regressão: embeddings sem linha em ``videos`` (ex.: DELETE durante a indexação) viravam
    hits fantasmas, sem título nem miniatura."""
    svc, vid = indexed
    store = svc.store
    red = svc.search(req("vermelho", SearchMode.VISUAL)).hits[0]
    frame = red.thumbnail_url.removeprefix("/frames/").removesuffix(".jpg")  # type: ignore[union-attr]
    emb = store.get_embeddings(store.visual_name, [frame])
    meta = {"video_id": "vid_ghost00000", "scene_idx": 0, "source": "scene_key", "model_rev": "x"}
    store.upsert_frames(["vid_ghost00000_f000000000"], emb, [{**meta, "t_sec": 0.0}])
    speech = store.get_embeddings(store.speech_name, [f"{vid}_w00000"])
    store.upsert_speech(
        ["vid_ghost00000_w00000"],
        speech,
        [
            {
                "video_id": "vid_ghost00000",
                "t_start": 0.0,
                "t_end": 12.0,
                "lang": "pt",
                "source": "asr",
            }
        ],
        ["taxa de aprendizado overfitting"],
    )
    for mode in SearchMode:
        hits = svc.search(req("vermelho taxa de aprendizado", mode, top_k=50)).hits
        assert hits and {h.video_id for h in hits} == {vid}, mode
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_weights_are_applied_to_the_fused_score(indexed: tuple[SearchService, str]) -> None:
    svc, _ = indexed
    default = svc.search(req("vermelho taxa", debug=True)).hits[0]
    assert default.debug is not None
    assert {default.debug[k] for k in ("rank_vis", "rank_sem", "rank_bm25")} == {1}
    assert default.score == pytest.approx((1.0 + 1.0 + 0.7) / 61)  # k=60, rank 1 nas três
    only_visual = svc.search(
        req("vermelho taxa", weights=FusionWeights(visual=1, speech_sem=0, speech_bm25=0))
    ).hits[0]
    assert only_visual.score == pytest.approx(1.0 / 61)
    speech_heavy = svc.search(
        req("vermelho taxa", weights=FusionWeights(visual=0, speech_sem=2, speech_bm25=0.5))
    ).hits[0]
    assert speech_heavy.score == pytest.approx(2.5 / 61)
