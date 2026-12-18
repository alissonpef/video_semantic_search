from __future__ import annotations

from pathlib import Path

import pytest

from ctrlf import config
from ctrlf.config import DEFAULT_MODELS_YAML, Settings, load_models_config


def make(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type]


def test_defaults_match_prd_cpu() -> None:
    s = make()
    assert s.profile == "cpu"
    assert s.fake_models is False
    assert s.data_dir == Path("/data")
    assert s.sqlite_path == Path("/data/sqlite/ctrlf.db")
    assert s.redis_url == "redis://redis:6379/0"
    assert (s.chroma_host, s.chroma_port) == ("chroma", 8000)
    assert s.visual_fps == 0.5
    assert s.detect_fps == 2
    assert (s.whisper_model, s.whisper_compute) == ("small", "int8")
    assert s.ollama_vlm_model == "qwen3-vl:2b"
    assert s.frame_dedup_cos == 0.95
    assert s.enable_youtube_ingest is False
    assert (s.max_video_minutes, s.max_upload_mb) == (60, 2048)
    assert s.vlm_chain == ["ollama", "none"]
    assert s.gemini_api_key == ""
    assert s.gemini_model == "gemini-3.5-flash-lite"
    assert (s.gemini_rpm, s.gemini_rpd) == (5, 150)
    assert s.gemini_fallback_model == "gemini-3.1-flash-lite"
    assert (s.rrf_k, s.fusion_bucket_s, s.temporal_nms_s) == (60, 10, 15)
    assert (s.fusion_w_visual, s.fusion_w_speech_sem, s.fusion_w_speech_bm25) == (1.0, 1.0, 0.7)


def test_gpu_profile_defaults() -> None:
    s = make(ctrlf_profile="gpu")
    assert s.visual_fps == 1.0
    assert s.detect_fps == 5
    assert (s.whisper_model, s.whisper_compute) == ("turbo", "int8_float16")
    assert s.ollama_vlm_model == "qwen3-vl:4b"


def test_gpu_small_profile_defaults() -> None:
    s = make(ctrlf_profile="gpu-small")
    assert (s.whisper_model, s.whisper_compute) == ("small", "int8_float16")
    assert s.ollama_vlm_model == "qwen3-vl:2b"


def test_explicit_value_beats_profile_default() -> None:
    s = make(ctrlf_profile="gpu", visual_fps=0.25, whisper_model="tiny")
    assert s.visual_fps == 0.25
    assert s.whisper_model == "tiny"


def test_env_vars_are_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CTRLF_PROFILE", "gpu-small")
    monkeypatch.setenv("CTRLF_FAKE_MODELS", "1")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VLM_PROVIDER_CHAIN", "ollama,gemini,none")
    monkeypatch.setenv("ENABLE_YOUTUBE_INGEST", "true")
    s = Settings(_env_file=None)
    assert s.profile == "gpu-small"
    assert s.fake_models is True
    assert s.sqlite_path == tmp_path / "sqlite" / "ctrlf.db"
    assert s.vlm_chain == ["ollama", "gemini", "none"]
    assert s.enable_youtube_ingest is True


def test_invalid_profile_rejected() -> None:
    with pytest.raises(ValueError):
        make(ctrlf_profile="tpu")


def test_models_yaml_resolves_inheritance() -> None:
    cfg = load_models_config(DEFAULT_MODELS_YAML)
    assert set(cfg) == {"cpu", "gpu", "gpu-small"}
    assert cfg["gpu-small"]["asr"] == {"name": "small", "compute_type": "int8_float16"}
    assert cfg["gpu-small"]["vlm_local"] == "qwen3-vl:2b"
    # herdado de gpu
    assert cfg["gpu-small"]["visual"] == cfg["gpu"]["visual"]


def test_models_yaml_revisions_are_pinned() -> None:
    cfg = load_models_config(DEFAULT_MODELS_YAML)
    for profile, block in cfg.items():
        for key in ("visual", "text_speech"):
            revision = block[key]["revision"]
            assert len(revision) == 40 and int(revision, 16) >= 0, f"{profile}.{key}: {revision!r}"


def test_models_yaml_found_when_package_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressão: instalado em site-packages (imagens Docker), o caminho relativo ao pacote não
    existe; o padrão deve cair em ./configs/models.yaml (WORKDIR /app)."""

    monkeypatch.setattr(config, "DEFAULT_MODELS_YAML", tmp_path / "site-packages" / "nope.yaml")
    monkeypatch.delenv("MODELS_YAML", raising=False)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "models.yaml").write_text(
        DEFAULT_MODELS_YAML.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    assert config.default_models_yaml() == tmp_path / "configs" / "models.yaml"
    assert make().models_yaml == tmp_path / "configs" / "models.yaml"
    assert set(load_models_config()) == {"cpu", "gpu", "gpu-small"}
    monkeypatch.setenv("MODELS_YAML", str(tmp_path / "x.yaml"))
    assert config.default_models_yaml() == tmp_path / "x.yaml"


def test_models_yaml_cycle_detected(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("a: {inherits: b}\nb: {inherits: a}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="circular"):
        load_models_config(path)
