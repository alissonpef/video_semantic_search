"""SigLIP 2 via PyTorch (D-03): lowercased text, `padding="max_length"`, 64 tokens."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from ctrlf.embed.base import VISUAL_DIM, l2_normalize
from ctrlf.embed.hub import prefer_local

log = logging.getLogger(__name__)
TEXT_MAX_LENGTH = 64


def _batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _as_tensor(output: Any) -> Any:
    """transformers 5.x returns ``ModelOutput`` with embedding in ``pooler_output`` (D-ADR-04)."""
    return getattr(output, "pooler_output", output)


class SiglipTorchEmbedder:
    """Implements ``ImageEmbedder`` and ``VisualTextEmbedder`` with a single loaded model."""

    dim = VISUAL_DIM

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        hf_id: str,
        revision: str,
        slug: str,
        device: str = "cpu",
        dtype: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.hf_id, self.revision, self.slug = hf_id, revision, slug
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size or (32 if device.startswith("cuda") else 8)
        self._model: Any = None
        self._processor: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: PLC0415
        from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

        log.info("loading %s@%s on %s", self.hf_id, self.revision[:8], self.device)
        kwargs: dict[str, Any] = {"revision": self.revision}
        if self.dtype == "float16":
            kwargs["dtype"] = torch.float16
        model = prefer_local(AutoModel.from_pretrained, self.hf_id, **kwargs)
        self._model = model.to(self.device).eval()
        self._processor = prefer_local(
            AutoProcessor.from_pretrained, self.hf_id, revision=self.revision
        )

    def _to_numpy(self, tensor: Any) -> np.ndarray:
        return l2_normalize(tensor.detach().float().cpu().numpy())

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        import torch  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        self._load()
        chunks = []
        for batch in _batches(list(frames_rgb), self.batch_size):
            images = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in batch]
            inputs = self._processor(images=images, return_tensors="pt").to(self.device)
            if self.dtype == "float16":
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.inference_mode():
                chunks.append(self._to_numpy(_as_tensor(self._model.get_image_features(**inputs))))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        import torch  # noqa: PLC0415

        self._load()
        chunks = []
        for batch in _batches([t.lower() for t in texts], self.batch_size * 4):
            inputs = self._processor(
                text=list(batch),
                padding="max_length",
                max_length=TEXT_MAX_LENGTH,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                chunks.append(self._to_numpy(_as_tensor(self._model.get_text_features(**inputs))))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def unload(self) -> None:
        """Release the model (and VRAM on the gpu profile) at the end of the stage."""
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
