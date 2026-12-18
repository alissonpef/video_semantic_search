"""Embedders determinísticos para testes/CI (PRD 6.8). Sem rede, sem GPU, sem modelos."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence

import numpy as np

from ctrlf.embed.base import SPEECH_DIM, VISUAL_DIM, l2_normalize

COLOR_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "vermelho": (1, 0, 0),
    "vermelha": (1, 0, 0),
    "red": (1, 0, 0),
    "verde": (0, 1, 0),
    "green": (0, 1, 0),
    "azul": (0, 0, 1),
    "blue": (0, 0, 1),
}
_TOKEN = re.compile(r"\w+", re.UNICODE)


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


class FakeImageEmbedder:
    """Dims 0-2 = cor média RGB do frame; resto zero; L2-normalizado."""

    slug = "fake-rgb768"
    revision = "fake"
    dim = VISUAL_DIM

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(frames_rgb), self.dim), dtype=np.float32)
        for i, frame in enumerate(frames_rgb):
            out[i, :3] = np.asarray(frame, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255.0
        return l2_normalize(out)

    def unload(self) -> None:
        return None


class FakeTextEmbedder:
    """Palavras de cor apontam para a mesma direção RGB dos frames; sem cor → vetor neutro."""

    slug = "fake-rgb768"
    dim = VISUAL_DIM

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _TOKEN.findall(_strip_accents(text.lower()))
            for token in tokens:
                if token in COLOR_DIRECTIONS:
                    out[i, :3] += COLOR_DIRECTIONS[token]
            if not out[i].any():
                out[i, -1] = 1.0  # ortogonal a todos os frames
        return l2_normalize(out)


class FakeSpeechEmbedder:
    """Saco de palavras com hash (384-d): textos com palavras em comum ficam próximos."""

    slug = "fake-bow384"
    revision = "fake"
    dim = SPEECH_DIM

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in _TOKEN.findall(_strip_accents(text.lower())):
                bucket = int.from_bytes(
                    hashlib.md5(token.encode(), usedforsecurity=False).digest()[:4], "little"
                )
                out[i, bucket % self.dim] += 1.0
            if not out[i].any():
                out[i, 0] = 1.0
        return l2_normalize(out)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def unload(self) -> None:
        return None
