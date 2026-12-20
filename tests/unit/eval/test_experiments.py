"""Harness dos experimentos E4-E10 (item 2.8) com fakes: sem rede, sem GPU, sem golden real."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import numpy as np
import pytest

from ctrlf.asr.base import TranscriptSegment
from ctrlf.config import Settings, load_models_config
from ctrlf.embed.fake import FakeImageEmbedder, FakeTextEmbedder
from ctrlf.eval.experiments.e6_onnx import cosine_parity, run_e6, spread_timestamps
from ctrlf.eval.experiments.e7_asr import WhisperVariant, run_e7, vtt_text
from ctrlf.eval.experiments.e9_identify import (
    CropGT,
    load_crops,
    normalize_label,
    run_e9,
    score_response,
)
from ctrlf.eval.experiments.harness import (
    ExperimentResult,
    ExperimentUnavailable,
    flatten,
    log_mlflow,
    write_result,
)
from ctrlf.eval.experiments.lab import write_models_yaml
from ctrlf.eval.experiments.visual_ablations import (
    e5_variants,
    hybrid_sampler,
    scene_key_sampler,
    uniform_sampler,
)
from ctrlf.eval.golden import GoldenQuery, Interval
from ctrlf.eval.metrics import (
    expected_calibration_error,
    normalize_transcript,
    word_error_rate,
)
from ctrlf.video.scenes import SceneSpan


def load_script(name: str) -> ModuleType:
    return import_module(f"ctrlf.eval.{name}")


# ---------- métricas novas ----------
def test_ece_reference_values() -> None:
    # bin (0.8, 0.9]: conf média 0.875, acurácia 0.5 -> 0.375; bin (0.1, 0.2]: 0.2 vs 0 -> 0.2
    ece = expected_calibration_error([0.9, 0.85, 0.2, 0.2], [True, False, False, False])
    assert ece == pytest.approx(0.5 * 0.375 + 0.5 * 0.2)
    # 0.8 fica no bin (0.7, 0.8], separado de 0.9
    two_bins = expected_calibration_error([0.9, 0.8], [True, False])
    assert two_bins == pytest.approx(0.5 * 0.1 + 0.5 * 0.8)
    assert expected_calibration_error([1.0, 0.0], [True, False]) == pytest.approx(0.0)
    assert expected_calibration_error([], []) == 0.0
    with pytest.raises(ValueError):
        expected_calibration_error([1.2], [True])


def test_wer_normalizes_case_and_punctuation() -> None:
    assert normalize_transcript("Olá,  Mundo!  É   isso.") == "olá mundo é isso"
    assert word_error_rate("Olá, mundo!", "olá mundo") == 0.0
    assert word_error_rate("a b c d", "a x c") == pytest.approx(0.5)  # 1 subst + 1 deleção
    with pytest.raises(ValueError):
        word_error_rate("...", "x")


# ---------- infra comum ----------
def test_flatten_write_and_unavailable_message(tmp_path: Path) -> None:
    assert flatten({"a": {"recall@5": 1, "ok": True, "name": "x"}, "b": 0.5}) == {
        "a.recall_at_5": 1.0,
        "a.ok": 1.0,
        "b": 0.5,
    }
    result = ExperimentResult(name="e5", params={"p": 1}, metrics={"v": {"recall@5": 0.5}})
    path = write_result(result, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "e5.json" and data["mlflow_experiment"] == "search-eval"
    exc = ExperimentUnavailable("falta X", "uv run algo")
    assert "PENDENTE" in str(exc) and "uv run algo" in str(exc)


def test_log_mlflow_uses_prd_experiment_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {"artifacts": []}
    fake = types.ModuleType("mlflow")
    fake.set_experiment = lambda name: calls.__setitem__("experiment", name)  # type: ignore[attr-defined]

    class Run:
        def __enter__(self) -> Run:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    fake.start_run = lambda run_name: Run()  # type: ignore[attr-defined]
    fake.log_params = lambda p: calls.__setitem__("params", p)  # type: ignore[attr-defined]
    fake.log_metrics = lambda m: calls.__setitem__("metrics", m)  # type: ignore[attr-defined]
    fake.log_artifact = calls["artifacts"].append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    result = ExperimentResult(name="e10", params={"model": "m"}, metrics={"r1@0.5": 0.25})
    path = write_result(result, tmp_path)
    log_mlflow(result, path)
    assert calls["experiment"] == "qvh-eval"
    assert calls["metrics"] == {"r1_at_0.5": 0.25} and calls["params"] == {"model": "m"}
    assert calls["artifacts"] == [str(path)]


def test_write_models_yaml_overrides_only_the_profile_block(tmp_path: Path) -> None:
    dest = write_models_yaml(
        tmp_path / "m.yaml", "cpu", {"visual": {"hf_id": "x/y", "revision": "abc"}}
    )
    cfg = load_models_config(dest)
    assert cfg["cpu"]["visual"]["hf_id"] == "x/y" and cfg["cpu"]["visual"]["runtime"] == "torch"
    assert cfg["gpu"]["visual"]["hf_id"] == "google/siglip2-base-patch16-224"
    assert cfg["gpu-small"]["asr"]["name"] == "small"  # herança já resolvida


# ---------- E5: estratégias de amostragem ----------
SCENES = [SceneSpan(0, 0.0, 4.0), SceneSpan(1, 4.0, 10.0)]


def test_samplers() -> None:
    uni = uniform_sampler(0.5)(SCENES, 10.0, 99)
    assert [s.t_sec for s in uni] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert {s.source for s in uni} == {"uniform"} and [s.scene_idx for s in uni] == [0, 0, 1, 1, 1]
    assert len(uniform_sampler(1.0)(SCENES, 10.0, 99)) == 10
    keys = scene_key_sampler()(SCENES, 10.0, 99)
    assert [(s.t_sec, s.source) for s in keys] == [(2.0, "scene_key"), (7.0, "scene_key")]
    hybrid = hybrid_sampler(0.5)(SCENES, 10.0, 99)
    assert [s.t_sec for s in hybrid] == [0.0, 2.0, 4.0, 6.0, 7.0, 8.0]
    assert set(e5_variants(0.5)) == {
        "uniform_0.5fps",
        "uniform_1fps",
        "scene_keyframes",
        "hybrid_0.5fps",
    }


# ---------- E6 ----------
def test_spread_timestamps_proportional_to_duration() -> None:
    pts = spread_timestamps([10.0, 30.0], 4)
    assert pts == [(0, 5.0), (1, 5.0), (1, 15.0), (1, 25.0)]
    assert len(spread_timestamps([5.0] * 7, 256)) == 256
    assert spread_timestamps([], 10) == []


def test_cosine_parity() -> None:
    a = np.eye(3, dtype=np.float32)
    assert cosine_parity(a, a) == {"cos_mean": 1.0, "cos_min": 1.0}
    b = a.copy()
    b[2] = [0, 1, 0]
    assert cosine_parity(a, b)["cos_min"] == 0.0
    with pytest.raises(ValueError):
        cosine_parity(a, a[:2])


class OnnxLikeImage(FakeImageEmbedder):
    """Outra implementação (como seria o SigLIP ONNX), com um ruído mínimo."""

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        return super().embed_images(frames_rgb) * 1.0001


def test_e6_parity_with_distinct_runtimes(settings: Settings, tmp_path: Path) -> None:
    def factory(s: Settings):  # type: ignore[no-untyped-def]
        runtime = load_models_config(s.models_yaml)[s.profile]["visual"]["runtime"]
        image = OnnxLikeImage() if runtime == "onnx" else FakeImageEmbedder()
        return image, FakeTextEmbedder()

    frames = [np.full((4, 4, 3), c, dtype=np.uint8) for c in ((255, 0, 0), (0, 255, 0))] * 3
    q = GoldenQuery(
        qid="q",
        query="vermelho",
        lang="pt",
        type="visual",
        relevant=[Interval(video_key="v", start=0, end=1)],
    )
    result = run_e6(settings, frames, [q], tmp_path, factory=factory)
    assert result.metrics["parity_vision"]["cos_min"] == pytest.approx(1.0, abs=1e-5)
    assert result.metrics["torch"]["vision"]["throughput_per_s"] > 0
    assert (
        result.params["onnx.impl"] == "OnnxLikeImage" and result.mlflow_experiment == "onnx-parity"
    )
    assert "speedup_vision" in result.metrics


def test_e6_refuses_when_factory_ignores_runtime(settings: Settings, tmp_path: Path) -> None:
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)]
    with pytest.raises(ExperimentUnavailable, match="mesma implementação"):
        run_e6(settings, frames, [], tmp_path)  # fábrica real em modo fake: Fake nos dois lados


# ---------- E7 ----------
VTT = """WEBVTT
Kind: captions
Language: pt

00:00:00.000 --> 00:00:02.000
Olá <c>pessoal</c>

00:00:02.000 --> 00:00:04.000
Olá <c>pessoal</c>
hoje &amp; amanhã
"""


def test_vtt_text_strips_timing_tags_and_repeats() -> None:
    assert vtt_text(VTT) == "Olá pessoal hoje & amanhã"


class ScriptedASR:
    requires_audio = True

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(self, path: Path, on_progress: Callable[[float], None] | None = None):  # type: ignore[no-untyped-def]
        return [TranscriptSegment(0.0, 1.0, self.text)]

    def unload(self) -> None:
        return None


def test_e7_wer_and_gpu_skip(tmp_path: Path) -> None:
    audio = tmp_path / "a.mp4"
    audio.write_bytes(b"x")
    vtt = tmp_path / "a.vtt"
    vtt.write_text(VTT, encoding="utf-8")
    texts = {"small": "olá pessoal hoje e amanhã", "turbo": "olá"}
    result = run_e7(
        audio,
        "Olá, pessoal! Hoje e amanhã.",
        vtt=vtt,
        factory=lambda v: ScriptedASR(texts[v.model]),  # type: ignore[arg-type,return-value]
        has_cuda=lambda: False,
        duration=lambda _p: 300.0,
    )
    assert result.metrics["small-int8-cpu"]["wer"] == 0.0
    assert "turbo-int8_float16-gpu" not in result.metrics
    assert "GPU" in result.details["skipped"]["turbo-int8_float16-gpu"]
    assert result.metrics["youtube-manual"]["wer"] == pytest.approx(0.2)  # "&" vs "e"
    only_gpu = [WhisperVariant("turbo", "turbo", "int8_float16", "cuda")]
    with pytest.raises(ExperimentUnavailable, match="nenhuma variante"):
        run_e7(audio, "x", variants=only_gpu, has_cuda=lambda: False, duration=lambda _p: 1.0)
    with pytest.raises(ExperimentUnavailable, match="ausente"):
        run_e7(tmp_path / "nada.mp4", "x")


# ---------- E9 ----------
def test_label_normalization_and_scoring() -> None:
    assert normalize_label(" Xícara  de Café ") == "xicara de cafe"
    gt = CropGT("v", 1.0, 0.5, 0.5, "xícara")
    body = {
        "final_label_pt": "caneca",
        "confidence": 0.4,
        "candidates": [{"label_pt": "caneca"}, {"label_pt": "Xicara"}],
    }
    out = score_response(gt, body, 12.0)
    assert not out.top1 and out.top5 and out.confidence == 0.4


def identify_api(responses: dict[str, dict[str, Any]], seen: list[dict[str, Any]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/videos":
            return httpx.Response(200, json=[{"id": "vid_1", "title": "cozinha"}])
        if request.url.path == "/identify":
            body = json.loads(request.content)
            seen.append(body)
            if body["provider"] == "ollama" and body["t"] == 2.0:
                return httpx.Response(503, json={"error": {"code": "VLM_UNAVAILABLE"}})
            return httpx.Response(200, json=responses[body["provider"]])
        return httpx.Response(404, json={"detail": "Not Found"})

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")


def test_e9_over_http_counts_errors_as_misses(tmp_path: Path) -> None:
    crops_path = tmp_path / "crops_gt.jsonl"
    crops_path.write_text(
        "\n".join(
            json.dumps({"video_key": "cozinha", "t": t, "x": 0.5, "y": 0.5, "label_pt": "xícara"})
            for t in (1.0, 2.0)
        ),
        encoding="utf-8",
    )
    crops = load_crops(crops_path)
    responses = {
        "none": {"final_label_pt": "caneca", "confidence": 0.3, "candidates": []},
        "ollama": {"final_label_pt": "Xícara", "confidence": 0.9, "candidates": []},
    }
    seen: list[dict[str, Any]] = []
    with identify_api(responses, seen) as client:
        result = run_e9(client, crops, ["none", "ollama"], vlm_model_tag="qwen3-vl:2b")
    assert result.metrics["none"]["top1"] == 0.0 and result.metrics["none"]["n"] == 2.0
    assert result.metrics["ollama"]["top1"] == 0.5  # 1 acerto + 1 erro HTTP
    assert result.details["http_errors"] == {"none": 0, "ollama": 1}
    assert seen[0]["video_id"] == "vid_1" and seen[0]["provider"] == "none"
    assert result.params["vlm_model_tag"] == "qwen3-vl:2b"


def test_e9_gemini_requires_opt_in_and_annotations(tmp_path: Path) -> None:
    with identify_api({}, []) as client:
        crops = [CropGT("cozinha", 1.0, 0.5, 0.5, "x")]
        with pytest.raises(ExperimentUnavailable, match="opt-in"):
            run_e9(client, crops, ["gemini"])
        with pytest.raises(ExperimentUnavailable, match="não indexados"):
            run_e9(client, [CropGT("outro", 1.0, 0.5, 0.5, "x")], ["none"])
    with pytest.raises(ExperimentUnavailable, match="crops_gt"):
        load_crops(tmp_path / "crops_gt.jsonl")


# ---------- CLI: falta de insumos do usuário -> exit 2 ----------
@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["e4", "--golden", "{tmp}/nada.jsonl"], "golden"),
        (["e8", "--golden", "{tmp}/nada.jsonl"], "golden"),
        (["e7"], "--audio"),
        (["e9", "--crops", "{tmp}/nada.jsonl"], "crops"),
        (["e10", "--videos-dir", "{tmp}/nada"], "QVHighlights"),
    ],
)
def test_run_experiments_exits_2_without_user_inputs(
    argv: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mod = load_script("run_experiments")
    args = [a.replace("{tmp}", str(tmp_path)) for a in argv]
    assert mod.main([*args, "--out-dir", str(tmp_path / "out"), "--work-dir", str(tmp_path)]) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_run_experiments_e4_exits_2_without_videos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    golden = tmp_path / "g.jsonl"
    golden.write_text(
        json.dumps(
            {
                "qid": "q1",
                "query": "vermelho",
                "lang": "pt",
                "type": "visual",
                "relevant": [{"video_key": "v1", "start": 0, "end": 4}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    videos = tmp_path / "videos.csv"
    videos.write_text(
        "video_key,source,ref,license,sha256,duration_s\nv1,own,v1.mp4,own,,12\n", encoding="utf-8"
    )
    mod = load_script("run_experiments")
    code = mod.main(
        [
            "e5",
            "--golden",
            str(golden),
            "--videos",
            str(videos),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--out-dir",
            str(tmp_path / "out"),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    err = capsys.readouterr().err
    assert code == 2 and "vídeos do golden ausentes" in err and "ctrlf eval experiment e5" in err
