"""Embedders (visual, visual text, speech) and factories based on profile/fake mode."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ctrlf.config import Settings, models_for_profile
from ctrlf.embed.base import ImageEmbedder, SpeechEmbedder, VisualTextEmbedder
from ctrlf.embed.fake import FakeImageEmbedder, FakeSpeechEmbedder, FakeTextEmbedder

# Collection slugs from PRD 5.8 (changing a model = new collection + reindex).
MODEL_SLUGS = {
    "google/siglip2-base-patch16-224": "siglip2-b16-224",
    "intfloat/multilingual-e5-small": "me5-small",
}


if TYPE_CHECKING:
    from ctrlf.embed.siglip_onnx import SiglipOnnxEmbedder
    from ctrlf.embed.siglip_torch import SiglipTorchEmbedder


def _slug(hf_id: str) -> str:
    from ctrlf.index.collections import slugify  # noqa: PLC0415

    return MODEL_SLUGS.get(hf_id) or slugify(hf_id)


@lru_cache(maxsize=4)
def _siglip(hf_id: str, revision: str, device: str, dtype: str | None) -> SiglipTorchEmbedder:
    from ctrlf.embed.siglip_torch import SiglipTorchEmbedder  # noqa: PLC0415

    return SiglipTorchEmbedder(hf_id, revision, _slug(hf_id), device=device, dtype=dtype)


@lru_cache(maxsize=4)
def _e5(hf_id: str, revision: str, device: str) -> SpeechEmbedder:
    from ctrlf.embed.e5 import E5Embedder  # noqa: PLC0415

    return E5Embedder(hf_id, revision, _slug(hf_id), device=device)


@lru_cache(maxsize=4)
def _siglip_onnx(hf_id: str, revision: str, onnx_dir: str, device: str) -> SiglipOnnxEmbedder:
    from ctrlf.embed.siglip_onnx import SiglipOnnxEmbedder  # noqa: PLC0415

    return SiglipOnnxEmbedder(hf_id, revision, _slug(hf_id), onnx_dir, device=device)


def visual_runtime(settings: Settings, spec: dict[str, Any]) -> str:
    """``EMBED_RUNTIME`` takes precedence over ``runtime`` in ``models.yaml`` (default torch)."""
    return settings.embed_runtime or str(spec.get("runtime", "torch"))


def get_image_embedder(settings: Settings, *, device: str | None = None) -> ImageEmbedder:
    if settings.fake_models:
        return FakeImageEmbedder()
    spec = models_for_profile(settings.profile, settings.models_yaml)["visual"]
    if visual_runtime(settings, spec) == "onnx":
        return _siglip_onnx(
            spec["hf_id"], spec["revision"], str(settings.onnx_dir), device or spec["device"]
        )
    return _siglip(spec["hf_id"], spec["revision"], device or spec["device"], spec.get("dtype"))


def get_visual_text_embedder(settings: Settings) -> VisualTextEmbedder:
    """SigLIP text runs on CPU in the API (PRD 5.1)."""
    if settings.fake_models:
        return FakeTextEmbedder()
    spec = models_for_profile(settings.profile, settings.models_yaml)["visual"]
    if visual_runtime(settings, spec) == "onnx":
        return _siglip_onnx(spec["hf_id"], spec["revision"], str(settings.onnx_dir), "cpu")
    return _siglip(spec["hf_id"], spec["revision"], "cpu", None)


def get_speech_embedder(settings: Settings, *, device: str = "cpu") -> SpeechEmbedder:
    if settings.fake_models:
        return FakeSpeechEmbedder()
    spec = models_for_profile(settings.profile, settings.models_yaml)["text_speech"]
    return _e5(spec["hf_id"], spec["revision"], device)
