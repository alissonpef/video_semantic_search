"""API ponta a ponta com fakes: upload → fila inline → indexação → consulta (RF-01..RF-18)."""

from __future__ import annotations

import shutil

import pytest

from ctrlf.db.sqlite import connect
from tests.integration.api.conftest import Env
from tests.integration.conftest import VIDEO

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def test_stream_supports_range_206(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    url = f"/videos/{first['video_id']}/stream"
    part = env.client.get(url, headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert part.headers["content-range"].startswith("bytes 0-99/")
    assert part.headers["content-type"] == "video/mp4"
    full = env.client.get(url)
    assert full.status_code == 200 and full.headers["accept-ranges"] == "bytes"
    assert int(full.headers["content-length"]) == VIDEO.stat().st_size
    assert env.client.get(url, headers={"Range": "bytes=100-199"}).content == full.content[100:200]


def test_stream_before_download_is_409(env: Env) -> None:
    vid = env.upload().json()["video_id"]  # ainda não indexado: arquivo não saiu de incoming/
    res = env.client.get(f"/videos/{vid}/stream")
    assert res.status_code == 409 and res.json()["error"]["code"] == "VIDEO_NOT_READY"


def test_scenes_of_fixture(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    scenes = env.client.get(f"/videos/{first['video_id']}/scenes").json()
    assert [s["idx"] for s in scenes] == [0, 1, 2]
    assert abs(scenes[1]["t_start"] - 4.0) <= 0.5 and abs(scenes[2]["t_start"] - 8.0) <= 0.5
    thumb = env.client.get(scenes[1]["thumbnail_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert thumb.content[:2] == b"\xff\xd8"


def test_transcript_endpoint(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    segs = env.client.get(f"/videos/{first['video_id']}/transcript").json()
    assert len(segs) == 3 and segs[0]["source"] == "asr"
    assert segs[0]["text"].startswith("Hoje vamos falar") and segs[1]["t_start"] == 4.0
    assert set(segs[0]) == {"t_start", "t_end", "text", "source"}


def test_list_videos_filters_by_status(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    assert [v["id"] for v in env.client.get("/videos?status=ready").json()] == [first["video_id"]]
    assert env.client.get("/videos?status=failed").json() == []
    assert env.client.get("/videos?status=bogus").status_code == 422


def test_delete_removes_files_rows_and_embeddings(indexed: tuple[Env, dict[str, str]]) -> None:
    env, first = indexed
    vid, settings = first["video_id"], env.rt.settings
    stored = next(settings.videos_dir.glob(f"{vid}.*"))
    thumb_dir = settings.thumbs_dir / vid
    assert stored.exists() and thumb_dir.exists()
    assert all(env.rt.store.count(n, vid) > 0 for n in _collections(env))

    res = env.client.delete(f"/videos/{vid}")
    assert res.status_code == 200 and res.json() == {"deleted": True}
    assert not stored.exists() and not thumb_dir.exists()
    assert all(env.rt.store.count(n, vid) == 0 for n in _collections(env))
    assert env.client.get(f"/videos/{vid}").status_code == 404
    assert env.client.get("/videos").json() == []
    for mode in ("visual", "speech", "hybrid"):
        hits = env.client.post("/search", json={"query": "vermelho overfitting", "mode": mode})
        assert hits.json()["hits"] == [], mode
    conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
    try:
        for table in ("scenes", "frames", "transcript_segments", "speech_windows", "jobs"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
            assert count == 0, table
        assert conn.execute("SELECT COUNT(*) FROM transcript_fts").fetchone()[0] == 0
    finally:
        conn.close()


def test_delete_removes_subtitles_and_leftovers_next_to_the_video(
    indexed: tuple[Env, dict[str, str]],
) -> None:
    """Regressão: legendas VTT do yt-dlp, downloads parciais e o temporário da normalização
    VFR→CFR ficavam em ``data/videos/`` depois do DELETE (só ``file_path`` era removido)."""
    env, first = indexed
    vid, videos_dir = first["video_id"], env.rt.settings.videos_dir
    leftovers = [videos_dir / f"{vid}{s}" for s in (".pt.vtt", ".en-orig.vtt", ".mp4.part")]
    leftovers.append(videos_dir / f"{vid}.cfr.mp4")
    for path in leftovers:
        path.write_bytes(b"x")
    keep = videos_dir / "vid_outro000000.pt.vtt"  # de outro vídeo: não pode ser tocado
    keep.write_bytes(b"x")
    assert env.client.delete(f"/videos/{vid}").status_code == 200
    assert [p.name for p in leftovers if p.exists()] == []
    assert keep.exists()


def test_delete_before_indexing_removes_incoming_file(env: Env) -> None:
    vid = env.upload().json()["video_id"]
    assert len(list(env.rt.settings.incoming_dir.glob("*"))) == 1
    assert env.client.delete(f"/videos/{vid}").status_code == 200
    assert list(env.rt.settings.incoming_dir.glob("*")) == []


def test_delete_reports_503_when_vector_store_is_down(
    indexed: tuple[Env, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    env, first = indexed

    def boom(_: str) -> None:
        raise ConnectionError("chroma fora")

    monkeypatch.setattr(env.rt.store, "delete_video", boom)
    res = env.client.delete(f"/videos/{first['video_id']}")
    assert res.status_code == 503
    assert env.client.get(f"/videos/{first['video_id']}").status_code == 200  # nada foi removido


def _collections(env: Env) -> tuple[str, str, str]:
    s = env.rt.store
    return s.visual_name, s.scenes_name, s.speech_name
