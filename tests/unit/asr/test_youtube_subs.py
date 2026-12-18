"""Escolha da legenda do YouTube (manual > automática; pt > en) e conversão em segmentos."""

from __future__ import annotations

import shutil
from pathlib import Path

from ctrlf.asr.youtube_subs import (
    classify,
    lang_of,
    load_captions,
    load_track,
    subtitle_files,
)
from tests.conftest import FIXTURES

VID = "vid_0123456789ab"
MANUAL = (
    "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nOlá, &quot;turma&quot;.\n\n"
    "00:03.000 --> 00:05.500\n<i>Vamos</i> começar.\n"
)
MANUAL_EN = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello class.\n"


def _write(directory: Path, lang: str, text: str) -> Path:
    path = directory / f"{VID}.{lang}.vtt"
    path.write_text(text, encoding="utf-8")
    return path


def test_lang_of_and_glob(tmp_path: Path) -> None:
    a = _write(tmp_path, "pt-BR", MANUAL)
    _write(tmp_path, "en-orig", MANUAL_EN)
    (tmp_path / "vid_other000000.pt.vtt").write_text(MANUAL, encoding="utf-8")
    assert lang_of(a, VID) == "pt-BR"
    assert [p.name for p in subtitle_files(tmp_path, VID)] == [
        f"{VID}.en-orig.vtt",
        f"{VID}.pt-BR.vtt",
    ]


def test_classify_manual_vs_auto() -> None:
    assert classify(MANUAL) == "yt_manual"
    assert classify((FIXTURES / "sample.vtt").read_text(encoding="utf-8")) == "yt_auto"


def test_manual_track_becomes_segments(tmp_path: Path) -> None:
    track = load_track(_write(tmp_path, "pt", MANUAL), VID)
    assert track is not None and track.source == "yt_manual" and track.base_lang == "pt"
    assert [(s.t_start, s.t_end, s.text, s.lang) for s in track.segments] == [
        (1.0, 3.0, 'Olá, "turma".', "pt"),
        (3.0, 5.5, "Vamos começar.", "pt"),
    ]


def test_auto_track_is_deduplicated(tmp_path: Path) -> None:
    shutil.copy(FIXTURES / "sample.vtt", tmp_path / f"{VID}.pt.vtt")
    track = load_track(tmp_path / f"{VID}.pt.vtt", VID)
    assert track is not None and track.source == "yt_auto"
    assert [s.text for s in track.segments][:2] == [
        "hoje vamos falar de gradiente",
        "a taxa & o passo",
    ]


def test_pick_best_prefers_manual_then_portuguese(tmp_path: Path) -> None:
    _write(tmp_path, "en", MANUAL_EN)
    shutil.copy(FIXTURES / "sample.vtt", tmp_path / f"{VID}.pt-orig.vtt")  # auto em pt
    captions = load_captions(subtitle_files(tmp_path, VID), VID)
    assert captions.manual is not None and captions.manual.lang == "en"  # manual vence auto
    assert captions.auto is not None and captions.auto.lang == "pt-orig"

    _write(tmp_path, "pt-BR", MANUAL)
    captions = load_captions(subtitle_files(tmp_path, VID), VID)
    assert captions.manual is not None and captions.manual.lang == "pt-BR"  # pt vence en


def test_other_languages_and_empty_files_are_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "es", MANUAL)
    _write(tmp_path, "pt", "WEBVTT\n\n")
    captions = load_captions(subtitle_files(tmp_path, VID), VID)
    assert captions.manual is None and captions.auto is None
