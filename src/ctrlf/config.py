"""Typed service settings and versioned model profiles."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypedDict

import yaml
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Profile = Literal["cpu", "gpu", "gpu-small"]


# Profile defaults apply only when an environment setting is unspecified.
class _ProfileDefaults(TypedDict):
    visual_fps: float
    detect_fps: float
    whisper_model: str
    whisper_compute: str
    ollama_vlm_model: str


_PROFILE_DEFAULTS: dict[Profile, _ProfileDefaults] = {
    "cpu": {
        "visual_fps": 0.5,
        "detect_fps": 2.0,
        "whisper_model": "small",
        "whisper_compute": "int8",
        "ollama_vlm_model": "qwen3-vl:2b",
    },
    "gpu": {
        "visual_fps": 1.0,
        "detect_fps": 5.0,
        "whisper_model": "turbo",
        "whisper_compute": "int8_float16",
        "ollama_vlm_model": "qwen3-vl:4b",
    },
    "gpu-small": {
        "visual_fps": 1.0,
        "detect_fps": 5.0,
        "whisper_model": "small",
        "whisper_compute": "int8_float16",
        "ollama_vlm_model": "qwen3-vl:2b",
    },
}

# Installed containers read the mounted profile catalog from the working directory.
DEFAULT_MODELS_YAML = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


def default_models_yaml() -> Path:
    """``MODELS_YAML`` > ``configs/models.yaml`` do checkout > ``./configs/models.yaml`` (cwd)."""
    if env := os.environ.get("MODELS_YAML"):
        return Path(env)
    if DEFAULT_MODELS_YAML.exists():
        return DEFAULT_MODELS_YAML
    return Path.cwd() / "configs" / "models.yaml"


class Settings(BaseSettings):
    """Read case-insensitive service settings from environment and dotenv."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    ctrlf_profile: Profile = "cpu"
    ctrlf_fake_models: bool = False
    ctrlf_fail_at_stage: str | None = None

    data_dir: Path = Path("/data")
    sqlite_path: Path | None = None
    redis_url: str = "redis://redis:6379/0"
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    mlflow_tracking_uri: str = "http://mlflow:5000"
    ctrlf_api_url: str = "http://localhost:8000"
    pexels_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))

    visual_fps: float | None = Field(default=None, gt=0, le=5)
    frame_dedup_cos: float = Field(default=0.95, ge=0, le=1)
    detect_fps: float | None = Field(default=None, gt=0, le=30)
    detect_conf: float = Field(default=0.4, ge=0, le=1)
    index_detect_track: bool = True
    index_chapters: bool = True
    asr_engine: Literal["faster_whisper", "none"] = "faster_whisper"
    whisper_model: str | None = None
    whisper_compute: str | None = None

    enable_youtube_ingest: bool = False
    ytdlp_cookies_file: str = ""
    max_video_minutes: int = Field(default=60, gt=0)
    max_upload_mb: int = Field(default=2048, gt=0)

    vlm_provider_chain: str = "ollama,none"
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_vlm_model: str | None = None
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_rpm: int = Field(default=5, ge=1)
    gemini_rpd: int = Field(default=150, ge=1)
    gemini_fallback_model: str = "gemini-3.1-flash-lite"

    rrf_k: int = Field(default=60, ge=1)
    fusion_bucket_s: float = Field(default=10.0, gt=0)
    fusion_w_visual: float = Field(default=1.0, ge=0)
    fusion_w_speech_sem: float = Field(default=1.0, ge=0)
    fusion_w_speech_bm25: float = Field(default=0.7, ge=0)
    temporal_nms_s: float = Field(default=15.0, ge=0)

    models_yaml: Path = Field(default_factory=default_models_yaml)
    # Keep the profile runtime when an override was not supplied.
    embed_runtime: Literal["torch", "onnx"] | None = None
    onnx_dir: Path = Path("models/onnx")

    @model_validator(mode="after")
    def _apply_profile_defaults(self) -> Settings:
        for name, value in _PROFILE_DEFAULTS[self.ctrlf_profile].items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        if self.sqlite_path is None:
            self.sqlite_path = self.data_dir / "sqlite" / "ctrlf.db"
        return self

    @property
    def profile(self) -> Profile:
        return self.ctrlf_profile

    @property
    def fake_models(self) -> bool:
        return self.ctrlf_fake_models

    @property
    def vlm_chain(self) -> list[str]:
        return [p.strip() for p in self.vlm_provider_chain.split(",") if p.strip()]

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def incoming_dir(self) -> Path:
        return self.data_dir / "incoming"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def crops_dir(self) -> Path:
        return self.data_dir / "crops"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_models_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Resolve inherited profiles from the model catalog."""
    yaml_path = path or default_models_yaml()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict) or any(
        not isinstance(key, str) or not isinstance(value, dict) for key, value in raw.items()
    ):
        raise ValueError(f"Expected named model profile objects in {yaml_path}")
    resolved: dict[str, dict[str, Any]] = {}

    def resolve(name: str, trail: tuple[str, ...] = ()) -> dict[str, Any]:
        if name in resolved:
            return resolved[name]
        if name in trail:
            raise ValueError(f"circular model profile inheritance: {' -> '.join((*trail, name))}")
        if name not in raw:
            raise KeyError(f"model profile {name!r} is missing from {yaml_path}")
        block = dict(raw[name])
        parent = block.pop("inherits", None)
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f"Parent profile for {name!r} must be a name")
        merged = {**resolve(parent, (*trail, name)), **block} if parent else block
        resolved[name] = merged
        return merged

    for profile in raw:
        resolve(profile)
    return resolved


def models_for_profile(profile: str, path: Path | None = None) -> dict[str, Any]:
    return load_models_config(path)[profile]
