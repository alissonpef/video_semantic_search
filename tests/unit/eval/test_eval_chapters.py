"""F1 das fronteiras de capítulos com tolerância de ±5 s (PRD 6.2)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ctrlf.eval.chapters import aggregate, boundaries_from_chapters, boundary_f1, load_gt


def test_boundary_f1_with_tolerance() -> None:
    s = boundary_f1([60.0, 125.0, 300.0], [62.0, 130.0, 200.0])
    assert s.tp == 2  # 60↔62 e 125↔130 (exatamente 5 s conta)
    assert s.precision == pytest.approx(2 / 3) and s.recall == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 / 3)


def test_boundary_matching_is_one_to_one() -> None:
    s = boundary_f1([100.0, 101.0], [100.5])
    assert s.tp == 1 and s.precision == 0.5 and s.recall == 1.0


def test_boundary_f1_edge_cases() -> None:
    assert boundary_f1([], []).f1 == 1.0
    assert boundary_f1([10.0], []).f1 == 0.0
    assert boundary_f1([], [10.0]).f1 == 0.0
    assert boundary_f1([10.0], [15.1]).tp == 0


def test_boundaries_from_chapters_and_aggregate() -> None:
    chapters = [{"t_start": 120.0}, {"t_start": 0.0}, {"t_start": 300.0}]
    assert boundaries_from_chapters(chapters) == [120.0, 300.0]
    summary = aggregate([boundary_f1([1.0], [1.0]), boundary_f1([50.0], [10.0])])
    assert summary["f1_at_5s"] == 0.5 and summary["n_videos"] == 2
    assert summary["n_chapters_mean"] == 2.0


def test_load_gt_validates(tmp_path: Path) -> None:
    path = tmp_path / "gt.jsonl"
    path.write_text('{"video_key": "own_a", "boundaries": [30, 10]}\n\n', encoding="utf-8")
    assert load_gt(path)[0].boundaries == [10.0, 30.0]
    assert load_gt(tmp_path / "missing.jsonl") == []
    path.write_text('{"video_key": "own_a", "boundaries": [0]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"gt\.jsonl:1"):
        load_gt(path)


def test_eval_chapters_script_exits_2_without_gt(tmp_path: Path) -> None:
    empty = tmp_path / "chapters_gt.jsonl"
    empty.write_text("", encoding="utf-8")
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "ctrlf.cli", "eval", "chapters", "--gt", str(empty)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 2 and "PENDENTE (usuário)" in proc.stderr
