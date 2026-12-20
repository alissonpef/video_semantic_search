"""Moment retrieval QVHighlights (PRD 6.2/E10): núcleo puro com scores sintéticos."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ctrlf.embed.fake import FakeImageEmbedder, FakeTextEmbedder
from ctrlf.eval.experiments.e10_qvh import run_e10
from ctrlf.eval.experiments.harness import ExperimentUnavailable
from ctrlf.eval.metrics import r1_at_iou, temporal_iou
from ctrlf.eval.qvh import (
    QVHQuery,
    SiglipClipScorer,
    clip_centers,
    evaluate,
    load_annotations,
    make_subset,
    moving_average,
    predict_window,
    read_ids,
)
from tests.conftest import ROOT


@pytest.mark.parametrize(
    ("a", "b", "iou"),
    [
        ((0, 10), (0, 10), 1.0),
        ((0, 10), (5, 15), 5 / 15),
        ((0, 10), (10, 20), 0.0),
        ((0, 10), (2, 4), 0.2),
        ((3, 3), (0, 10), 0.0),
    ],
)
def test_temporal_iou(a: tuple[float, float], b: tuple[float, float], iou: float) -> None:
    assert temporal_iou(a, b) == pytest.approx(iou)
    assert temporal_iou(b, a) == pytest.approx(iou)


def test_r1_at_iou_any_gt_window_counts() -> None:
    preds = [(0.0, 10.0), (20.0, 30.0), (0.0, 4.0)]
    gts = [[(0.0, 8.0)], [(100.0, 110.0), (21.0, 30.0)], [(0.0, 10.0)]]
    assert r1_at_iou(preds, gts, 0.5) == pytest.approx(2 / 3)  # IoU 0.8, 0.9, 0.4
    assert r1_at_iou(preds, gts, 0.85) == pytest.approx(1 / 3)
    assert r1_at_iou([], [], 0.5) == 0.0
    with pytest.raises(ValueError):
        r1_at_iou(preds, gts[:1], 0.5)


def test_clip_centers_two_seconds() -> None:
    assert clip_centers(6.0) == [1.0, 3.0, 5.0]
    assert clip_centers(150.0)[:2] == [1.0, 3.0] and len(clip_centers(150.0)) == 75
    assert clip_centers(5.0) == [1.0, 3.0, 4.5]  # último clipe parcial: centro de [4, 5)


def test_moving_average_three_with_edges() -> None:
    np.testing.assert_allclose(moving_average([0, 3, 6, 0]), [1.5, 3.0, 3.0, 3.0])
    with pytest.raises(ValueError):
        moving_average([1, 2], window=2)


def test_predict_window_contiguous_run_containing_argmax() -> None:
    # pico principal nos clipes 5-8; um segundo trecho alto (14-16) fica separado
    scores = [0.0] * 20
    for i in (5, 6, 7, 8):
        scores[i] = 1.0
    for i in (14, 15, 16):
        scores[i] = 0.8
    s = moving_average(scores)
    thr = s.mean() + 0.5 * s.std()
    assert all(s[i] >= thr for i in (14, 15, 16)) and s[4] < thr and s[9] < thr
    assert predict_window(scores) == (5 * 2.0, 9 * 2.0)  # só o trecho que contém o argmax


def test_predict_window_clips_to_duration_and_flat_scores() -> None:
    assert predict_window([1.0, 1.0, 1.0], duration=5.0) == (0.0, 5.0)  # std 0: tudo ≥ limiar
    # argmax abaixo do limiar (9 altos e 1 baixo): janela = clipe do argmax
    s = [1.0] * 9 + [0.0]
    start, end = predict_window(s, smooth=1)
    assert end - start == 2.0 and start == 0.0


def q(
    qid: int, vid: str, windows: Sequence[tuple[float, float]], duration: float = 20.0
) -> QVHQuery:
    return QVHQuery(qid=qid, query="vermelho", vid=vid, duration=duration, windows=tuple(windows))


def test_evaluate_with_synthetic_scores_and_missing_video() -> None:
    peaks = {"a": 2, "b": 7}  # clipe do pico

    def scorer(query: QVHQuery) -> np.ndarray:
        if query.vid == "gone":
            raise FileNotFoundError("gone.mp4")
        s = np.zeros(10)
        s[peaks[query.vid]] = 1.0
        return s

    queries = [
        q(1, "a", [(2.0, 8.0)]),  # previsto (2, 8) -> IoU 1
        q(2, "b", [(0.0, 4.0)]),  # previsto (12, 18) -> IoU 0
        q(3, "gone", [(0.0, 2.0)]),
    ]
    report = evaluate(queries, scorer)
    assert [r.pred for r in report.results] == [(2.0, 8.0), (12.0, 18.0)]
    assert report.metrics == {"r1@0.5": 0.5, "r1@0.7": 0.5, "n": 2.0, "n_missing": 1.0}
    assert report.missing == [3]


def test_subset_is_deterministic_and_skips_queries_without_gt(tmp_path: Path) -> None:
    rows = [
        {
            "qid": i,
            "query": f"q{i}",
            "vid": f"v{i}_0.0_150.0",
            "duration": 150,
            "relevant_windows": [[0, 10]] if i % 3 else [],
        }
        for i in range(30)
    ]
    path = tmp_path / "val.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    anns = load_annotations(path)
    assert anns[1].windows == ((0.0, 10.0),) and anns[1].duration == 150.0
    ids = make_subset(anns, 5)
    assert len(ids) == 5 and all(i % 3 for i in ids)
    assert make_subset(list(reversed(anns)), 5) == ids


def test_committed_subset_has_100_unique_ids() -> None:
    ids = read_ids(ROOT / "configs" / "eval" / "qvh" / "val_subset_ids.txt")
    assert len(ids) == 100 and len(set(ids)) == 100


class ColorFrames:
    """Provedor injetável: vídeo "red" é vermelho em 4-12 s e azul no resto."""

    def frames(self, vid: str, times: Sequence[float]) -> list[np.ndarray | None]:
        if vid != "red":
            raise FileNotFoundError(vid)
        out: list[np.ndarray | None] = []
        for t in times:
            color = (255, 0, 0) if 4.0 <= t < 12.0 else (0, 0, 255)
            out.append(np.full((8, 8, 3), color, dtype=np.uint8))
        out[0] = None  # frame ilegível não quebra
        return out


def test_siglip_scorer_and_run_e10_with_fakes(tmp_path: Path) -> None:
    ann = tmp_path / "val.jsonl"
    ann.write_text(
        json.dumps(
            {
                "qid": 7,
                "query": "vermelho",
                "vid": "red",
                "duration": 30,
                "relevant_windows": [[4, 12]],
            }
        )
        + "\n"
        + json.dumps(
            {
                "qid": 8,
                "query": "red",
                "vid": "missing",
                "duration": 20,
                "relevant_windows": [[0, 2]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ids = tmp_path / "ids.txt"
    ids.write_text("# comentário\n7\n8\n", encoding="utf-8")
    scorer = SiglipClipScorer(ColorFrames(), FakeImageEmbedder(), FakeTextEmbedder())
    scores = scorer(q(7, "red", [(4.0, 12.0)], duration=30.0))
    assert len(scores) == 15 and int(np.argmax(scores)) in (2, 3, 4, 5)
    result = run_e10(ann, ids, ColorFrames(), FakeImageEmbedder(), FakeTextEmbedder(), tmp_path)
    assert result.metrics["n"] == 1.0 and result.metrics["n_missing"] == 1.0
    assert result.metrics["r1@0.5"] == 1.0 and result.mlflow_experiment == "qvh-eval"
    assert (tmp_path / "qvh_per_query.csv").read_text(encoding="utf-8").startswith("qid,vid")


def test_run_e10_unavailable_without_annotations(tmp_path: Path) -> None:
    with pytest.raises(ExperimentUnavailable, match="annotations"):
        run_e10(
            tmp_path / "x.jsonl",
            tmp_path / "ids.txt",
            ColorFrames(),
            FakeImageEmbedder(),
            FakeTextEmbedder(),
            tmp_path,
        )
