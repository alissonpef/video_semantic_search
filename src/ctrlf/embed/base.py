"""Embedder protocols. All return L2-normalized ``float32`` arrays of shape ``(N, dim)``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

VISUAL_DIM = 768
SPEECH_DIM = 384


@runtime_checkable
class ImageEmbedder(Protocol):
    slug: str
    revision: str
    dim: int

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        """``frames_rgb``: ``uint8`` arrays of shape (H, W, 3) in RGB order."""
        ...

    def unload(self) -> None: ...


@runtime_checkable
class VisualTextEmbedder(Protocol):
    """Text tower of the visual model (same vector space as ``ImageEmbedder``)."""

    slug: str
    dim: int

    def embed_text(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class SpeechEmbedder(Protocol):
    slug: str
    revision: str
    dim: int

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def unload(self) -> None: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Normalize rows; zero rows remain zero (no NaNs)."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.asarray(x / np.where(norms == 0, 1.0, norms))
