"""``ctrlf.eval.eval_identify`` e ``ctrlf.bench.bench_identify`` contra a API com fakes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.db.sqlite import open_database
from ctrlf.eval.calibration import JSON_NAME, PKL_NAME, load_calibrator, load_crops_gt
from ctrlf.pipeline.stages import Runtime
from ctrlf.schemas.primitives import new_video_id
from ctrlf.schemas.videos import VideoSource, VideoStatus
from tests.integration.conftest import VIDEO


def load_script(name: str) -> ModuleType:
    category = "bench" if name.startswith("bench_") else "eval"
    return import_module(f"ctrlf.{category}.{name}")


@pytest.fixture
def api(
    settings: Settings, rt: Runtime, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, str]]:
    assert settings.sqlite_path is not None
    conn = open_database(settings.sqlite_path)
    video_id = new_video_id()
    VideoRepo(conn).create(
        video_id, source=VideoSource.UPLOAD, file_path=str(VIDEO), title="fixture"
    )
    VideoRepo(conn).update_probe(
        video_id, duration_s=12.0, fps=10.0, width=320, height=240, has_audio=False
    )
    VideoRepo(conn).set_status(video_id, VideoStatus.READY)
    conn.close()
    with TestClient(
        create_app(settings, services=Services(settings, bus=rt.bus, store=rt.store))
    ) as c:
        yield c, video_id


class _Reuse:
    """Substitui ``httpx.Client(base_url=..., timeout=...)`` dos scripts pelo TestClient."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    def __call__(self, *args: object, **kwargs: object) -> _Reuse:
        return self

    def __enter__(self) -> TestClient:
        return self.client

    def __exit__(self, *exc: object) -> None:
        return None


def test_eval_identify_without_annotations_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = load_script("eval_identify")
    assert script.main(["--gt", str(tmp_path / "crops_gt.jsonl")]) == 2
    assert "missing annotations" in capsys.readouterr().err
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    assert script.main(["--gt", str(empty)]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"video_key": "v", "t": 1, "x": 2, "y": 0, "label_pt": "a"}\n', encoding="utf-8"
    )
    assert script.main(["--gt", str(bad)]) == 2
    assert "bad.jsonl:1" in capsys.readouterr().err


def test_eval_identify_end_to_end_with_calibration(
    api: tuple[TestClient, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = api
    script = load_script("eval_identify")
    monkeypatch.setattr(script.httpx, "Client", _Reuse(client))
    first = client.post(
        "/identify", json={"video_id": _, "t": 1, "x": 0.5, "y": 0.5, "provider": "none"}
    )
    top_label = first.json()["final_label_pt"]
    gt = tmp_path / "crops_gt.jsonl"
    lines = [
        json.dumps(
            {
                "video_key": "fixture",
                "t": (i % 11) + 0.5,
                "x": 0.5,
                "y": 0.5,
                "label_pt": top_label if i % 2 == 0 else "outra coisa",
            }
        )
        for i in range(100)
    ]
    gt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(load_crops_gt(gt)) == 100
    out_dir, results = tmp_path / "calib", tmp_path / "identify.json"
    code = script.main(
        [
            "--gt",
            str(gt),
            "--providers",
            "none",
            "--calibrate",
            "--out-dir",
            str(out_dir),
            "--results",
            str(results),
        ]
    )
    assert code == 0
    report = json.loads(results.read_text(encoding="utf-8"))
    assert report["providers"]["none"]["top1"] == pytest.approx(0.5)
    assert report["providers"]["none"]["top5"] == pytest.approx(0.5)
    cal = report["calibration"]
    assert cal["n"] == 100 and "ece_after" in cal
    assert (out_dir / PKL_NAME).is_file() and (out_dir / JSON_NAME).is_file()
    assert load_calibrator([out_dir / JSON_NAME]) is not None


def test_eval_identify_skips_calibration_below_100(
    api: tuple[TestClient, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = api
    script = load_script("eval_identify")
    monkeypatch.setattr(script.httpx, "Client", _Reuse(client))
    gt = tmp_path / "crops_gt.jsonl"
    gt.write_text(
        json.dumps({"video_key": "fixture", "t": 1, "x": 0.5, "y": 0.5, "label_pt": "x"}) + "\n",
        encoding="utf-8",
    )
    out_dir, results = tmp_path / "calib", tmp_path / "r.json"
    assert (
        script.main(
            [
                "--gt",
                str(gt),
                "--providers",
                "none",
                "--calibrate",
                "--out-dir",
                str(out_dir),
                "--results",
                str(results),
            ]
        )
        == 0
    )
    assert "skipped" in json.loads(results.read_text(encoding="utf-8"))["calibration"]
    assert not out_dir.exists()


def test_bench_identify_reports_latency(
    api: tuple[TestClient, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    client, video_id = api
    script = load_script("bench_identify")
    monkeypatch.setattr(script.httpx, "Client", _Reuse(client))
    code = script.main(
        ["--video-id", video_id, "--n", "3", "--warmup", "1", "--target-ms", "60000"]
    )
    assert code == 0
    assert '"p95_ms"' in capsys.readouterr().out
    assert script.main(["--video-id", "vid_000000000000", "--n", "1"]) == 2
