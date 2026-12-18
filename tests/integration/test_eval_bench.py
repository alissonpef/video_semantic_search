"""Eval e benchmarks de ponta a ponta com fakes, sobre a fixture (sem golden set real)."""

from __future__ import annotations

import json
import shutil
from importlib import import_module
from pathlib import Path
from types import ModuleType

import chromadb
import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.bench.metrics import PeakRam, latency_summary, run_index_bench, time_calls
from ctrlf.config import Settings
from ctrlf.db.sqlite import connect
from ctrlf.embed import get_image_embedder, get_speech_embedder
from ctrlf.eval.golden import GoldenQuery, Interval
from ctrlf.index.chroma_store import ChromaStore
from ctrlf.pipeline.index_video import execute as run
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.queue.client import InlineQueue
from tests.integration.conftest import VIDEO

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def load_script(name: str) -> ModuleType:
    return import_module(f"ctrlf.eval.{name}")


def q(qid: str, text: str, lang: str, type_: str, span: tuple[float, float]) -> GoldenQuery:
    start, end = span
    return GoldenQuery(
        qid=qid,
        query=text,
        lang=lang,  # type: ignore[arg-type]
        type=type_,  # type: ignore[arg-type]
        relevant=[Interval(video_key="fixture", start=start, end=end)],
    )


GOLDEN = [
    q("g1", "vermelho", "pt", "visual", (0, 4)),
    q("g2", "red", "en", "visual", (0, 4)),
    q("g3", "azul", "pt", "visual", (4, 8)),
    q("g4", "blue", "en", "visual", (4, 8)),
    q("g5", "gradiente descendente", "pt", "speech", (0, 3.5)),
    q("g6", "taxa de aprendizado", "pt", "speech", (4, 7.5)),
    q("g7", "overfitting", "pt", "speech", (8, 11.5)),
]


@pytest.fixture
def client(settings: Settings, rt: Runtime):  # type: ignore[no-untyped-def]

    def runner(task):  # type: ignore[no-untyped-def]
        conn = connect(settings.sqlite_path)  # type: ignore[arg-type]
        try:
            run(rt, task, conn)
        finally:
            conn.close()

    queue = InlineQueue(runner)
    app = create_app(settings, services=Services(settings, queue=queue, bus=rt.bus, store=rt.store))
    with TestClient(app) as c:
        with VIDEO.open("rb") as fh:
            res = c.post(
                "/videos/upload",
                files={"file": ("fixture.mp4", fh, "video/mp4")},
                data={"options": json.dumps({"title": "fixture"})},
            )
        assert res.status_code == 202
        queue.run_pending()
        yield c


def test_run_eval_end_to_end_on_fixture(client: TestClient) -> None:
    mod = load_script("eval_golden")
    report, runs = mod.run_eval(client, GOLDEN, ["visual", "speech", "hybrid"], 10)
    assert report["visual"]["n"] == 7.0
    # só as 4 queries visuais são significativas para o embedder fake (cor ↔ palavra de cor)
    assert report["visual_breakdown"]["type:visual"] == {
        "recall@1": 1.0,
        "recall@5": 1.0,
        "recall@10": 1.0,
        "mrr@10": 1.0,
        "n": 4.0,
    }
    assert set(report["E1"]) == {"bm25", "e5", "bm25+e5"} and report["E1"]["bm25"]["n"] == 3.0
    # a fixture tem 12 s: com NMS de 15 s só sobra 1 hit por query, que casa com a cena certa
    assert report["E3"]["n_pairs"] == 2 and report["E3"]["gap_pt_recall@5"] == 0.0
    assert {r.query.qid for r in runs["hybrid"]} == {q.qid for q in GOLDEN}
    assert report["speech"]["recall@5"] > 0


def test_run_eval_reports_missing_videos(client: TestClient) -> None:
    mod = load_script("eval_golden")
    ghost = q("x", "vermelho", "pt", "visual", (0, 4)).model_copy(
        update={"relevant": [Interval(video_key="outro", start=0, end=1)]}
    )
    with pytest.raises(mod.MissingVideos, match="outro"):
        mod.run_eval(client, [ghost], ["visual"], 10)


def test_write_per_query_csv(client: TestClient, tmp_path: Path) -> None:
    mod = load_script("eval_golden")
    _, runs = mod.run_eval(client, GOLDEN[:2], ["visual"], 5)
    out = tmp_path / "per_query.csv"
    mod.write_per_query(out, runs)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("run,qid,type,lang") and len(lines) == 3 and "vermelho" in lines[1]


def test_index_bench_reports_metrics_and_cleans_up(settings: Settings, tmp_path: Path) -> None:
    def factory(s: Settings, work: Path) -> Runtime:
        store = ChromaStore(
            chromadb.PersistentClient(path=str(work / "chroma")),
            get_image_embedder(s).slug,
            get_speech_embedder(s).slug,
        )
        return Runtime(s, store, Models(s))

    result = run_index_bench(settings, VIDEO, runtime_factory=factory)
    m = result.metrics
    assert result.status.value == "succeeded"
    assert 11.5 < m["duration_s"] < 12.5 and m["n_scenes"] == 3 and m["n_frames"] >= 6
    assert m["index_s"] > 0 and m["index_rt_factor"] == pytest.approx(
        m["index_s"] / m["duration_s"], rel=0.01
    )
    assert m["peak_ram_mb"] > 50 and m["derived_mb"] > 0 and m["storage_mb_per_hour"] > 0
    assert "download" in result.stage_seconds and "visual_embed" in result.stage_seconds
    assert m["index_s"] < sum(result.stage_seconds.values()) + 1e-6  # download fora da conta
    assert not list(Path(settings.data_dir).glob("ctrlf_bench_*"))


def test_peak_ram_tracks_allocation() -> None:
    with PeakRam(interval_s=0.01) as ram:
        block = bytearray(80 * 1024 * 1024)
        for i in range(0, len(block), 4096):
            block[i] = 1  # força a residência das páginas
    assert ram.peak_mb > 80 and len(block) > 0


def test_latency_helpers() -> None:
    lat = time_calls(lambda _i: None, 20)
    assert len(lat) == 20 and all(v >= 0 for v in lat)
    s = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["p50_ms"] == 3.0 and s["max_ms"] == 100.0 and s["p95_ms"] > s["p50_ms"]
