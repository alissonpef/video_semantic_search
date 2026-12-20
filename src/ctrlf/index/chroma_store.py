"""Wrapper do ChromaDB: 3 coleções cosseno, embeddings sempre calculados por nós (PRD 5.8)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ctrlf.config import Settings
from ctrlf.index.collections import SCENES_PREFIX, SPEECH_PREFIX, VISUAL_PREFIX, collection_name

log = logging.getLogger(__name__)
UPSERT_BATCH = 500  # o Chroma limita o tamanho de cada requisição


@dataclass(frozen=True)
class Hit:
    id: str
    distance: float  # cosseno: 0 = idêntico
    metadata: dict[str, Any]
    document: str | None = None

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


def make_client(settings: Settings) -> Any:
    """Cliente HTTP do Chroma em modo servidor (api e worker não compartilham diretório)."""
    import chromadb  # noqa: PLC0415

    return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)


def close_client(client: Any) -> None:
    """Libera handles de um cliente Chroma local (evita vazamento de FDs / EMFILE no Windows)."""
    close = getattr(client, "close", None)
    if callable(close):
        close()
        return
    try:
        system = getattr(client, "_system", None)
    except KeyError:
        return
    stop = getattr(system, "stop", None)
    if callable(stop):
        try:
            stop()
        except Exception:
            log.debug("falha ao parar sistema local do Chroma", exc_info=True)
    ident = getattr(client, "_identifier", None)
    if ident is not None:
        try:
            from chromadb.api.shared_system_client import SharedSystemClient  # noqa: PLC0415

            SharedSystemClient._identifier_to_system.pop(ident, None)
        except Exception:
            log.debug("falha ao limpar cache do SharedSystemClient", exc_info=True)


def _where(video_ids: Sequence[str] | None) -> dict[str, Any] | None:
    return {"video_id": {"$in": list(video_ids)}} if video_ids is not None else None


class ChromaStore:
    def __init__(self, client: Any, visual_slug: str, speech_slug: str) -> None:
        self.client = client
        self.visual_name = collection_name(VISUAL_PREFIX, visual_slug)
        self.scenes_name = collection_name(SCENES_PREFIX, visual_slug)
        self.speech_name = collection_name(SPEECH_PREFIX, speech_slug)
        self._cols: dict[str, Any] = {}

    def _col(self, name: str) -> Any:
        if name not in self._cols:
            self._cols[name] = self.client.get_or_create_collection(
                name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
            )
        return self._cols[name]

    def ping(self) -> None:
        self.client.heartbeat()

    # ---------- escrita (upsert idempotente: IDs determinísticos) ----------
    def _upsert(
        self,
        name: str,
        ids: Sequence[str],
        embeddings: np.ndarray,
        metadatas: Sequence[dict[str, Any]],
        documents: Sequence[str] | None = None,
    ) -> None:
        if not (len(ids) == len(embeddings) == len(metadatas)):
            raise ValueError("ids, embeddings e metadatas devem ter o mesmo tamanho")
        col = self._col(name)
        for start in range(0, len(ids), UPSERT_BATCH):
            sl = slice(start, start + UPSERT_BATCH)
            kwargs: dict[str, Any] = {
                "ids": list(ids[sl]),
                "embeddings": np.asarray(embeddings[sl], dtype=np.float32).tolist(),
                "metadatas": list(metadatas[sl]),
            }
            if documents is not None:
                kwargs["documents"] = list(documents[sl])
            col.upsert(**kwargs)

    def upsert_frames(
        self, ids: Sequence[str], embeddings: np.ndarray, metadatas: Sequence[dict[str, Any]]
    ) -> None:
        self._upsert(self.visual_name, ids, embeddings, metadatas)

    def upsert_scenes(
        self, ids: Sequence[str], embeddings: np.ndarray, metadatas: Sequence[dict[str, Any]]
    ) -> None:
        self._upsert(self.scenes_name, ids, embeddings, metadatas)

    def upsert_speech(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        metadatas: Sequence[dict[str, Any]],
        documents: Sequence[str],
    ) -> None:
        self._upsert(self.speech_name, ids, embeddings, metadatas, documents)

    # ---------- leitura ----------
    def _query(
        self, name: str, emb: np.ndarray, n: int, video_ids: Sequence[str] | None
    ) -> list[Hit]:
        if video_ids is not None and not video_ids:
            return []
        col = self._col(name)
        total = col.count()
        if total == 0:
            return []
        res = col.query(
            query_embeddings=[np.asarray(emb, dtype=np.float32).tolist()],
            n_results=min(n, total),
            where=_where(video_ids),
            include=["metadatas", "distances", "documents"],
        )
        docs = (res.get("documents") or [[]])[0] or [None] * len(res["ids"][0])
        return [
            Hit(id=i, distance=float(d), metadata=dict(m or {}), document=doc)
            for i, d, m, doc in zip(
                res["ids"][0], res["distances"][0], res["metadatas"][0], docs, strict=True
            )
        ]

    def query_visual(
        self, emb: np.ndarray, n: int = 200, video_ids: Sequence[str] | None = None
    ) -> list[Hit]:
        return self._query(self.visual_name, emb, n, video_ids)

    def query_scenes(
        self, emb: np.ndarray, n: int = 50, video_ids: Sequence[str] | None = None
    ) -> list[Hit]:
        return self._query(self.scenes_name, emb, n, video_ids)

    def query_speech(
        self, emb: np.ndarray, n: int = 50, video_ids: Sequence[str] | None = None
    ) -> list[Hit]:
        return self._query(self.speech_name, emb, n, video_ids)

    def get_embeddings(self, name: str, ids: Sequence[str]) -> np.ndarray:
        got = self._col(name).get(ids=list(ids), include=["embeddings"])
        return np.asarray(got["embeddings"], dtype=np.float32)

    def count(self, name: str, video_id: str | None = None) -> int:
        col = self._col(name)
        if video_id is None:
            return int(col.count())
        return len(col.get(where={"video_id": video_id}, include=[])["ids"])

    # ---------- remoção ----------
    def delete_video(self, video_id: str) -> None:
        for name in (self.visual_name, self.scenes_name, self.speech_name):
            self._col(name).delete(where={"video_id": video_id})

    def delete_ids(self, name: str, ids: Sequence[str]) -> None:
        if ids:
            self._col(name).delete(ids=list(ids))
