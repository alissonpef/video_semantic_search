from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ctrlf.asr import get_asr
from ctrlf.asr.base import ASR
from ctrlf.asr.fake import DEFAULT_TRANSCRIPT, FakeASR
from ctrlf.asr.faster_whisper_asr import FasterWhisperASR
from ctrlf.config import Settings
from tests.conftest import FIXTURES


def test_fake_asr_reads_transcript_and_reports_progress() -> None:
    seen: list[float] = []
    segs = FakeASR(FIXTURES / "transcript.json").transcribe(Path("x.mp4"), seen.append)
    assert [s.text for s in segs][1].startswith("A taxa de aprendizado")
    assert all(s.t_end > s.t_start and s.lang == "pt" for s in segs)
    assert seen == [1.0]


def test_packaged_default_matches_test_fixture() -> None:
    assert json.loads(DEFAULT_TRANSCRIPT.read_text("utf-8")) == json.loads(
        (FIXTURES / "transcript.json").read_text("utf-8")
    )


def test_get_asr_factory(settings: Settings) -> None:
    assert isinstance(get_asr(settings), FakeASR)
    assert get_asr(settings.model_copy(update={"asr_engine": "none"})) is None
    real = get_asr(Settings(_env_file=None, ctrlf_fake_models=False))
    assert isinstance(real, ASR) and real.requires_audio is True  # type: ignore[union-attr]
    assert (real.model_name, real.compute_type, real.device) == ("small", "int8", "cpu")  # type: ignore[union-attr]
    gpu = get_asr(Settings(_env_file=None, ctrlf_fake_models=False, ctrlf_profile="gpu"))
    assert (gpu.model_name, gpu.device) == ("turbo", "cuda")  # type: ignore[union-attr]


def test_faster_whisper_wrapper_maps_segments_without_loading_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    class FakeModel:
        def transcribe(self, path: str, vad_filter: bool, beam_size: int):  # type: ignore[no-untyped-def]
            assert vad_filter is True and beam_size == 5
            segs = [
                SimpleNamespace(start=0.0, end=2.0, text=" olá mundo ", avg_logprob=-0.2),
                SimpleNamespace(start=2.0, end=4.0, text="   ", avg_logprob=-0.9),
                SimpleNamespace(start=4.0, end=8.0, text="tchau", avg_logprob=-0.4),
            ]
            return iter(segs), SimpleNamespace(language="pt", duration=8.0)

    asr = FasterWhisperASR("tiny", "int8")
    asr._model = FakeModel()
    progress: list[float] = []
    out = asr.transcribe(Path("a.mp4"), progress.append)
    assert [(s.text, s.lang) for s in out] == [
        ("olá mundo", "pt"),
        ("tchau", "pt"),
    ]  # vazio descartado
    assert progress == [0.25, 0.5, 1.0, 1.0]
    asr.unload()
    assert asr._model is None
