"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import shutil

import pytest

from tests.integration.api.conftest import Env

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def test_search_endpoint_finds_red_scene(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    res = env.client.post("/search", json={"query": "vermelho", "mode": "visual", "top_k": 3})
    assert res.status_code == 200
    body = res.json()
    assert 0 <= body["hits"][0]["t_best"] < 4.0 and body["hits"][0]["video_id"] == first["video_id"]
    assert env.client.get(body["hits"][0]["thumbnail_url"]).status_code == 200


def test_search_speech_mode_and_request_weights(indexed: tuple[Env, dict[str, str]]) -> None:
    env, _ = indexed
    res = env.client.post("/search", json={"query": "overfitting", "mode": "speech"})
    hit = res.json()["hits"][0]
    assert 8.0 <= hit["t_best"] < 12.0 and "Overfitting" in hit["transcript_snippet"]
    assert "speech_bm25" in hit["modalities"]
    # Pesos da requisição chegam à fusão: só o BM25 (peso 2, rank 1) pontua => 2/(60+1).
    weights = {"visual": 0, "speech_sem": 0, "speech_bm25": 2}
    res = env.client.post(
        "/search", json={"query": "overfitting", "mode": "hybrid", "weights": weights}
    )
    assert res.json()["hits"][0]["score"] == pytest.approx(2 / 61)
    default = env.client.post("/search", json={"query": "overfitting", "mode": "hybrid"})
    assert default.json()["hits"][0]["score"] != pytest.approx(2 / 61)


def test_search_validation_errors_are_422(env: Env) -> None:
    assert env.client.post("/search", json={"query": ""}).status_code == 422
    assert env.client.post("/search", json={"query": "a", "mode": "x"}).status_code == 422
    assert env.client.post("/search", json={"query": "a", "top_k": 99}).status_code == 422
