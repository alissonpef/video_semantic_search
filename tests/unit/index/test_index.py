from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import chromadb
import numpy as np
import pytest

from ctrlf.db.repo import MediaRepo, VideoRepo
from ctrlf.index.chroma_store import ChromaStore, close_client
from ctrlf.index.fts import build_match_query, search_bm25
from ctrlf.schemas.videos import VideoSource


@pytest.fixture
def store(tmp_path: Path) -> Iterator[ChromaStore]:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    try:
        yield ChromaStore(client, "m-1", "s-1")
    finally:
        close_client(client)


def test_close_client_releases_persistent_client_handles(tmp_path: Path) -> None:
    """Regressão: ``PersistentClient`` vazava file descriptors (EMFILE) e travava rmtree."""
    chroma_dir = tmp_path / "chroma_leak"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    client.get_or_create_collection("regression_test")
    close_client(client)
    shutil.rmtree(chroma_dir)
    assert not chroma_dir.exists()


def unit(i: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1
    return v


def meta(video: str, t: float) -> dict:
    return {"video_id": video, "t_sec": t, "scene_idx": 0, "source": "uniform", "model_rev": "r"}


def test_collection_names(store: ChromaStore) -> None:
    assert (store.visual_name, store.scenes_name, store.speech_name) == (
        "visual_frames__m-1",
        "scenes__m-1",
        "speech_segments__s-1",
    )


def test_upsert_is_idempotent_and_query_orders_by_cosine(store: ChromaStore) -> None:
    embs = np.stack([unit(0), unit(1), unit(2)])
    ids = ["a", "b", "c"]
    for _ in range(2):  # reexecução não duplica (RNF-10)
        store.upsert_frames(ids, embs, [meta("v1", 1), meta("v1", 2), meta("v2", 3)])
    assert store.count(store.visual_name) == 3
    q = unit(0) * 0.9 + unit(1) * 0.1
    hits = store.query_visual(q, n=200)
    assert [h.id for h in hits] == ["a", "b", "c"]
    assert hits[0].similarity == pytest.approx(0.9 / np.hypot(0.9, 0.1), abs=1e-3)
    assert hits[0].metadata["video_id"] == "v1"


def test_video_filter_and_empty_filter(store: ChromaStore) -> None:
    store.upsert_frames(["a", "b"], np.stack([unit(0), unit(1)]), [meta("v1", 1), meta("v2", 2)])
    assert [h.id for h in store.query_visual(unit(0), video_ids=["v2"])] == ["b"]
    assert store.query_visual(unit(0), video_ids=[]) == []
    assert store.query_visual(unit(0), video_ids=["nenhum"]) == []


def test_query_on_empty_collection_returns_nothing(store: ChromaStore) -> None:
    assert store.query_visual(unit(0)) == []
    assert store.query_speech(unit(0)) == []


def test_speech_collection_returns_documents(store: ChromaStore) -> None:
    store.upsert_speech(
        ["w0"],
        np.stack([unit(3)]),
        [{"video_id": "v1", "t_start": 0.0, "t_end": 9.0, "lang": "pt", "source": "asr"}],
        ["texto da janela"],
    )
    (hit,) = store.query_speech(unit(3))
    assert hit.document == "texto da janela" and hit.metadata["t_end"] == 9.0


def test_delete_video_removes_from_all_collections(store: ChromaStore) -> None:
    store.upsert_frames(["a", "b"], np.stack([unit(0), unit(1)]), [meta("v1", 1), meta("v2", 2)])
    store.upsert_scenes(["s0"], np.stack([unit(0)]), [{"video_id": "v1", "scene_idx": 0}])
    store.upsert_speech(["w0"], np.stack([unit(0)]), [{"video_id": "v1"}], ["x"])
    store.delete_video("v1")
    assert [h.id for h in store.query_visual(unit(0))] == ["b"]
    assert store.query_scenes(unit(0)) == [] and store.query_speech(unit(0)) == []


def test_get_embeddings_and_length_validation(store: ChromaStore) -> None:
    store.upsert_frames(["a"], np.stack([unit(2)]), [meta("v", 0)])
    assert store.get_embeddings(store.visual_name, ["a"])[0].tolist() == unit(2).tolist()
    with pytest.raises(ValueError):
        store.upsert_frames(["a", "b"], np.stack([unit(0)]), [meta("v", 0)])


def test_large_upserts_are_batched(store: ChromaStore) -> None:
    n = 1203
    embs = np.tile(unit(0), (n, 1))
    store.upsert_frames([f"f{i}" for i in range(n)], embs, [meta("v", i) for i in range(n)])
    assert store.count(store.visual_name) == n and store.count(store.visual_name, "v") == n


# ---------- FTS ----------
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("taxa de aprendizado", '"taxa" OR "de" OR "aprendizado"'),
        ('  "gradiente"  descendente! ', '"gradiente" OR "descendente"'),
        ("a-b c_d", '"a" OR "b" OR "c_d"'),
        ("???", None),
        ("", None),
    ],
)
def test_build_match_query(query: str, expected: str | None) -> None:
    assert build_match_query(query) == expected


def seed(db: sqlite3.Connection) -> None:
    videos = VideoRepo(db)
    for vid, sha in (("vid_a", "a" * 64), ("vid_b", "b" * 64)):
        videos.create(vid, source=VideoSource.UPLOAD, sha256=sha)
    media = MediaRepo(db)
    media.replace_transcript(
        "vid_a",
        [
            {"t_start": 0, "t_end": 4, "text": "o gradiente descendente atualiza pesos"},
            {"t_start": 4, "t_end": 8, "text": "a taxa de aprendizado controla o passo"},
        ],
        "asr",
    )
    media.replace_transcript(
        "vid_b", [{"t_start": 1, "t_end": 3, "text": "taxa de câmbio hoje"}], "asr"
    )


def test_bm25_ranks_and_filters(db: sqlite3.Connection) -> None:
    seed(db)
    hits = search_bm25(db, "taxa de aprendizado")
    assert hits[0].text.startswith("a taxa de aprendizado") and hits[0].video_id == "vid_a"
    scores = [h.score for h in hits]
    assert len(hits) >= 2 and scores == sorted(scores)  # bm25 do FTS5: menor = melhor
    only_b = search_bm25(db, "taxa", video_ids=["vid_b"])
    assert [h.video_id for h in only_b] == ["vid_b"]
    assert search_bm25(db, "taxa", video_ids=[]) == []
    assert search_bm25(db, "inexistente") == []


def test_bm25_is_diacritic_insensitive_and_survives_hostile_input(db: sqlite3.Connection) -> None:
    seed(db)
    assert search_bm25(db, "CAMBIO")[0].video_id == "vid_b"
    assert search_bm25(db, '" OR 1=1 --') == []  # não quebra a sintaxe do MATCH
    # operadores FTS5 viram termos literais entre aspas: não levantam erro de sintaxe
    assert isinstance(search_bm25(db, "NEAR(a b) AND NOT"), list)
