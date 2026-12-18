from __future__ import annotations

import json
from pathlib import Path

import pytest

from ctrlf.eval.validate import main, validate

HEADER = "video_key,source,ref,license,sha256,duration_s\n"


def write_videos(path: Path, rows: list[str]) -> Path:
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def write_queries(path: Path, queries: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")
    return path


def q(qid: str, **kw: object) -> dict:
    base = {
        "qid": qid,
        "query": "carro vermelho",
        "lang": "pt",
        "type": "visual",
        "relevant": [{"video_key": "pexels_1", "start": 1.0, "end": 5.0}],
    }
    return {**base, **kw}


@pytest.fixture
def videos(tmp_path: Path) -> Path:
    return write_videos(
        tmp_path / "v.csv", ["pexels_1,pexels,123,pexels,,30.0", "own_1,own,aula.mp4,own,,60.0"]
    )


def run(golden: Path, videos: Path, **kw: object) -> tuple[list[str], int, int]:
    return validate(golden, videos, min_queries=1, min_videos=1, check_composition=False, **kw)  # type: ignore[arg-type]


def test_valid_set_has_no_errors(tmp_path: Path, videos: Path) -> None:
    golden = write_queries(tmp_path / "g.jsonl", [q("g1"), q("g2", type="speech")])
    assert run(golden, videos) == ([], 2, 2)


@pytest.mark.parametrize(
    ("override", "needle"),
    [
        ({"relevant": [{"video_key": "nao_existe", "start": 0, "end": 1}]}, "inexistente"),
        ({"relevant": [{"video_key": "pexels_1", "start": 5, "end": 5}]}, "start"),
        ({"relevant": [{"video_key": "pexels_1", "start": 0, "end": 31}]}, "excede"),
        ({"relevant": [{"video_key": "pexels_1", "start": -1, "end": 3}]}, "start"),
        ({"relevant": []}, "relevant"),
        ({"lang": "fr"}, "lang"),
        ({"type": "audio"}, "type"),
        ({"query": ""}, "query"),
        ({"extra": 1}, "extra"),
    ],
)
def test_rejects_invalid_rows(tmp_path: Path, videos: Path, override: dict, needle: str) -> None:
    golden = write_queries(tmp_path / "g.jsonl", [q("g1", **override)])
    errors, *_ = run(golden, videos)
    assert errors and needle in " ".join(errors)


def test_rejects_duplicate_qid_and_bad_json(tmp_path: Path, videos: Path) -> None:
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        json.dumps(q("g1")) + "\n" + json.dumps(q("g1")) + "\n{not json\n", encoding="utf-8"
    )
    errors, *_ = run(golden, videos)
    assert any("duplicado" in e for e in errors)
    assert any(":3:" in e for e in errors)


def test_rejects_bad_manifest(tmp_path: Path) -> None:
    bad = tmp_path / "v.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    golden = write_queries(tmp_path / "g.jsonl", [q("g1")])
    errors, *_ = run(golden, bad)
    assert errors and "cabeçalho" in errors[0]


def test_manifest_source_and_duplicates(tmp_path: Path) -> None:
    v = write_videos(tmp_path / "v.csv", ["a,vimeo,1,x,,5", "b,pexels,2,x,,5", "b,pexels,3,x,,5"])
    golden = write_queries(
        tmp_path / "g.jsonl", [q("g1", relevant=[{"video_key": "b", "start": 0, "end": 1}])]
    )
    errors, *_ = run(golden, v)
    assert errors


def test_missing_golden_file_is_an_error_not_a_crash(tmp_path: Path, videos: Path) -> None:
    """Regressão: antes, um JSONL inexistente levantava FileNotFoundError (traceback)."""
    errors, n, _ = run(tmp_path / "nao_existe.jsonl", videos)
    assert n == 0 and errors and "nao_existe.jsonl" in errors[0]


def test_non_hex_sha256_rejected(tmp_path: Path) -> None:
    """Regressão: só o tamanho era checado; um hash com 'z' ou maiúsculas passava."""
    golden = write_queries(tmp_path / "g.jsonl", [q("g1")])
    for bad in ("z" * 64, "A" * 64):
        v = write_videos(tmp_path / "v.csv", [f"pexels_1,pexels,123,pexels,{bad},30.0"])
        errors, *_ = run(golden, v)
        assert errors and "sha256" in errors[0]
    ok = write_videos(tmp_path / "v.csv", [f"pexels_1,pexels,123,pexels,{'a' * 64},30.0"])
    assert run(golden, ok)[0] == []


def test_utf8_bom_from_windows_editors_is_accepted(tmp_path: Path) -> None:
    """Regressão: CSV/JSONL salvos com BOM (Excel, Bloco de Notas) falhavam no cabeçalho/JSON."""
    v = tmp_path / "v.csv"
    v.write_text(HEADER + "pexels_1,pexels,123,pexels,,30.0\n", encoding="utf-8-sig")
    golden = tmp_path / "g.jsonl"
    golden.write_text(json.dumps(q("g1")) + "\n", encoding="utf-8-sig")
    assert run(golden, v) == ([], 1, 1)


def test_minimums_enforced(tmp_path: Path, videos: Path) -> None:
    golden = write_queries(tmp_path / "g.jsonl", [q("g1")])
    errors, *_ = validate(golden, videos, min_queries=60, min_videos=15, check_composition=False)
    assert any("mínimo de 60 queries" in e for e in errors)
    assert any("mínimo de 15 vídeos" in e for e in errors)


def test_composition_requires_parallel_en_with_same_gt(tmp_path: Path, videos: Path) -> None:
    queries = (
        [
            q(f"vp{i}", relevant=[{"video_key": "pexels_1", "start": i, "end": i + 1}])
            for i in range(25)
        ]
        + [
            q(f"ve{i}", lang="en", relevant=[{"video_key": "pexels_1", "start": i, "end": i + 1}])
            for i in range(10)
        ]
        + [q(f"s{i}", type="speech") for i in range(15)]
        + [q(f"m{i}", type="mixed") for i in range(10)]
    )
    golden = write_queries(tmp_path / "g.jsonl", queries)
    errors, n, _ = validate(golden, videos, min_queries=60, min_videos=1)
    assert n == 60 and errors == []
    # EN sem par PT com o mesmo GT
    broken = [
        {**x, "relevant": [{"video_key": "pexels_1", "start": 20.0, "end": 29.0}]}
        if x["lang"] == "en"
        else x
        for x in queries
    ]
    golden2 = write_queries(tmp_path / "g2.jsonl", broken)
    errors2, *_ = validate(golden2, videos, min_queries=60, min_videos=1)
    assert any("GT idêntico" in e for e in errors2)


def test_cli_exit_codes_and_output(
    tmp_path: Path, videos: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = write_queries(tmp_path / "g.jsonl", [q("g1")])
    args = [
        str(golden),
        "--videos",
        str(videos),
        "--min-queries",
        "1",
        "--min-videos",
        "1",
        "--no-composition",
    ]
    assert main(args) == 0
    assert capsys.readouterr().out.strip() == "OK: 1 queries, 2 videos, 0 erros"
    assert main([str(golden), "--videos", str(videos)]) == 1
