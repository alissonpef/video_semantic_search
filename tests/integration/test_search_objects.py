"""Filtro ``SearchRequest.object_classes`` (PRD 5.11, RF-25) sobre a fixture indexada com fakes."""

from __future__ import annotations

import shutil
import sqlite3

import pytest

from ctrlf.db.repo_tracks import TrackRepo, TrackRow
from ctrlf.embed import get_speech_embedder, get_visual_text_embedder
from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Runtime
from ctrlf.schemas.search import SearchMode, SearchRequest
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
        modality_timeout_s=30.0,
    )
    return svc, vid


def search(svc: SearchService, query: str, **kw: object):  # type: ignore[no-untyped-def]
    return svc.search(SearchRequest(query=query, mode=SearchMode.VISUAL, top_k=3, **kw))  # type: ignore[arg-type]


def test_without_object_classes_nothing_changes(
    indexed: tuple[SearchService, str], db: sqlite3.Connection
) -> None:
    svc, vid = indexed
    before = search(svc, "azul").hits
    TrackRepo(db).replace(vid, [TrackRow(0, "car", 0.0, 1.0, 3, 0.9, 0.5)])
    for kw in ({}, {"object_classes": None}, {"object_classes": []}):
        after = search(svc, "azul", **kw).hits
        assert [(h.t_best, h.rank) for h in after] == [(h.t_best, h.rank) for h in before]


def test_object_classes_keeps_only_hits_whose_window_has_the_class(
    indexed: tuple[SearchService, str], db: sqlite3.Connection
) -> None:
    svc, vid = indexed
    # cena azul = [4, 8): um carro aparece só nela; uma pessoa só na vermelha [0, 4)
    TrackRepo(db).replace(
        vid,
        [TrackRow(0, "car", 5.0, 6.0, 3, 0.9, 5.5), TrackRow(1, "person", 0.5, 1.5, 3, 0.8, 1.0)],
    )
    hits = search(svc, "azul", object_classes=["car"]).hits
    assert hits and all(h.t_start <= 6.0 and h.t_end >= 5.0 for h in hits)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert 4.0 <= hits[0].t_best < 8.0

    # a consulta "vermelho" acha a cena vermelha, mas sem carro nela o 1º hit muda/some
    red = search(svc, "vermelho", object_classes=["car"]).hits
    assert all(not (0.0 <= h.t_best < 4.0) for h in red)
    assert search(svc, "vermelho", object_classes=["dog"]).hits == []
    both = search(svc, "vermelho", object_classes=["dog", "person"]).hits
    assert both and 0.0 <= both[0].t_best < 4.0
