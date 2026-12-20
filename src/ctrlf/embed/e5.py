"""multilingual-e5-small (384-d): prefixos ``query: `` / ``passage: ``, pooling por média."""

from __future__ import annotations

import gc
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from ctrlf.embed.base import SPEECH_DIM, l2_normalize
from ctrlf.embed.hub import prefer_local

log = logging.getLogger(__name__)
MAX_TOKENS = 512


class E5Embedder:
    dim = SPEECH_DIM

    def __init__(
        self, hf_id: str, revision: str, slug: str, device: str = "cpu", batch_size: int = 16
    ) -> None:
        self.hf_id, self.revision, self.slug = hf_id, revision, slug
        self.device, self.batch_size = device, batch_size
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

        log.info("carregando %s@%s em %s", self.hf_id, self.revision[:8], self.device)
        self._tokenizer = prefer_local(
            AutoTokenizer.from_pretrained, self.hf_id, revision=self.revision
        )
        self._model = prefer_local(AutoModel.from_pretrained, self.hf_id, revision=self.revision)
        self._model = self._model.to(self.device).eval()

    def _embed(self, prefixed: Sequence[str]) -> np.ndarray:
        import torch  # noqa: PLC0415

        self._load()
        out = []
        for start in range(0, len(prefixed), self.batch_size):
            batch = self._tokenizer(
                list(prefixed[start : start + self.batch_size]),
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            out.append(l2_normalize(pooled.float().cpu().numpy()))
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([f"query: {t}" for t in texts])

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([f"passage: {t}" for t in texts])

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
