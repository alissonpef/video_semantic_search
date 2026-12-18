"""Parser WebVTT e dedup de roll-up (RF-19)."""

from __future__ import annotations

import pytest

from ctrlf.asr.vtt import (
    VttCue,
    clean_text,
    dedup_rollup,
    has_inline_timing,
    parse_timestamp,
    parse_vtt,
    rollup_ratio,
)
from tests.conftest import FIXTURES

SAMPLE = (FIXTURES / "sample.vtt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("00:00:01.000", 1.0),
        ("01:02:03.456", 3723.456),
        ("02:03.5", 123.5),
        ("00:05.010", 5.01),
        ("00:00:02,250", 2.25),
    ],
)
def test_parse_timestamp_with_and_without_hours(raw: str, expected: float) -> None:
    assert parse_timestamp(raw) == pytest.approx(expected)


def test_parse_timestamp_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_timestamp("1.5s")


def test_clean_text_removes_inline_tags_and_entities() -> None:
    raw = "a<00:00:02.800><c> taxa</c><c.colorE5E5E5> &amp;</c> <v Ana>n&atilde;o&nbsp;sei</v>"
    assert clean_text(raw) == "a taxa & não sei"
    assert clean_text("&lt;b&gt; literal") == "<b> literal"  # entidade decodificada após as tags


def test_parse_vtt_skips_header_note_style_and_blank_lines() -> None:
    cues = parse_vtt(SAMPLE)
    assert len(cues) == 6
    assert cues[0] == VttCue(0.0, 2.31, ("hoje vamos falar de gradiente",))
    assert cues[2].lines == ("hoje vamos falar de gradiente", "a taxa & o passo")
    assert cues[4].start == pytest.approx(5.01) and cues[4].end == pytest.approx(8.0)  # sem horas
    assert cues[-1] == VttCue(3600.0, 3601.5, ("fim <sem tags>",))  # identificador ignorado
    assert all("STYLE" not in c.text and "NOTE" not in c.text for c in cues)


def test_parse_vtt_handles_bom_crlf_and_whitespace_separator() -> None:
    raw = (
        "\ufeffWEBVTT\r\n\r\n00:01.000 --> 00:02.000\r\nolá\r\n \r\n"
        "00:02.000 --> 00:03.000\r\nmundo\r\n"
    )
    cues = parse_vtt(raw)
    assert [(c.start, c.text) for c in cues] == [(1.0, "olá"), (2.0, "mundo")]


def test_dedup_rollup_keeps_only_new_lines() -> None:
    cues = dedup_rollup(parse_vtt(SAMPLE))
    assert [c.text for c in cues] == [
        "hoje vamos falar de gradiente",
        "a taxa & o passo",
        "o modelo não decora dados",
        "fim <sem tags>",
    ]
    # cues de transição (10 ms) só estendem o anterior
    assert cues[0].end == pytest.approx(2.32) and cues[1].start == pytest.approx(2.32)


def test_dedup_rollup_keeps_manual_captions_untouched() -> None:
    raw = "WEBVTT\n\n00:01.000 --> 00:02.000\nOlá.\n\n00:02.000 --> 00:04.000\nTudo bem?\n"
    cues = parse_vtt(raw)
    assert dedup_rollup(cues) == cues
    assert rollup_ratio(cues) == 0.0 and not has_inline_timing(raw)


def test_rollup_signals_in_auto_captions() -> None:
    assert has_inline_timing(SAMPLE)
    assert rollup_ratio(parse_vtt(SAMPLE)) >= 0.5
