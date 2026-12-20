"""SigLIP 2 zero-shot over the PT-BR vocabulary (PRD 5.13, step 5).

Vocabulary = ``configs/vocab/coco80_ptbr.tsv`` U ``configs/vocab/objects_ptbr.txt``
(deduplicated; COCO takes precedence), prompt ``"uma foto de {label_pt}"``. Text embeddings
are computed once and cached on disk per model + revision + vocabulary content.

SigLIP logits: ``logit = exp(logit_scale) * cos(img, txt) + logit_bias``
(``SiglipModel.forward`` in transformers). ``prob = softmax(logits)`` over the vocabulary; since
``logit_bias`` is constant across labels, it cancels out in softmax and only the scale matters.
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ctrlf.embed.base import ImageEmbedder, VisualTextEmbedder, l2_normalize
from ctrlf.schemas.identify import Candidate

log = logging.getLogger(__name__)

PROMPT_TEMPLATE = "uma foto de {label_pt}"
DEFAULT_LOGIT_SCALE = 10.0  # only for embedders without a learned scale (fakes)
COCO_FILE = "coco80_ptbr.tsv"
OBJECTS_FILE = "objects_ptbr.txt"


@dataclass(frozen=True)
class VocabEntry:
    label_pt: str
    label_en: str


def normalize_label(text: str) -> str:
    """Lowercase, strip accents, and collapse whitespace (for label matching)."""
    decomposed = unicodedata.normalize("NFD", text.strip().casefold())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return " ".join(stripped.split())


def read_coco_tsv(path: Path) -> list[VocabEntry]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[1:]:  # header label_en<TAB>label_pt
        if line.strip():
            en, pt = line.split("\t")
            out.append(VocabEntry(label_pt=pt.strip(), label_en=en.strip()))
    return out


def read_objects_txt(path: Path) -> list[VocabEntry]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        pt, _, en = line.partition("\t")
        out.append(VocabEntry(label_pt=pt.strip(), label_en=(en or pt).strip()))
    return out


def load_vocabulary(vocab_dir: Path) -> list[VocabEntry]:
    """Union of COCO-80 and custom objects, deduplicated by normalized PT label."""
    seen: set[str] = set()
    vocab: list[VocabEntry] = []
    for entry in read_coco_tsv(vocab_dir / COCO_FILE) + read_objects_txt(vocab_dir / OBJECTS_FILE):
        key = normalize_label(entry.label_pt)
        if key not in seen:
            seen.add(key)
            vocab.append(entry)
    return vocab


def resolve_logit_scale(embedder: Any) -> float:
    """``exp(logit_scale)`` from loaded SigLIP; fakes without scale use ``DEFAULT_LOGIT_SCALE``."""
    value = getattr(embedder, "logit_scale", None)
    if callable(value):
        value = value()
    if value is not None:
        return float(value)
    load = getattr(embedder, "_load", None)
    if callable(load):
        load()
        param = getattr(getattr(embedder, "_model", None), "logit_scale", None)
        if param is not None:
            return float(param.detach().float().exp().item())
    return DEFAULT_LOGIT_SCALE


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=-1, keepdims=True))


class ZeroShotClassifier:
    def __init__(
        self,
        vocab: Sequence[VocabEntry],
        text_embedder: VisualTextEmbedder,
        image_embedder: ImageEmbedder,
        cache_dir: Path,
    ) -> None:
        if not vocab:
            raise ValueError("empty vocabulary")
        self.vocab = list(vocab)
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.cache_dir = cache_dir
        self._text: np.ndarray | None = None
        self._scale: float | None = None

    @property
    def cache_path(self) -> Path:
        rev = str(getattr(self.text_embedder, "revision", "na"))
        content = (
            PROMPT_TEMPLATE + "\n" + "\n".join(f"{e.label_pt}\t{e.label_en}" for e in self.vocab)
        )
        digest = hashlib.sha1(content.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
        return self.cache_dir / f"{self.text_embedder.slug}__{rev[:12]}__{digest}.npz"

    def _load_or_compute(self) -> tuple[np.ndarray, float]:
        if self._text is not None and self._scale is not None:
            return self._text, self._scale
        path = self.cache_path
        if path.exists():
            with np.load(path) as data:
                text, scale = data["text"].astype(np.float32), float(data["logit_scale"])
            log.info("vocabulary embeddings loaded from cache %s", path.name)
        else:
            prompts = [PROMPT_TEMPLATE.format(label_pt=e.label_pt) for e in self.vocab]
            text = l2_normalize(self.text_embedder.embed_text(prompts))
            scale = resolve_logit_scale(self.text_embedder)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Unique temp filename: concurrent API threadpool requests or orphaned temps
            # from crashed processes will not collide on the same file.
            tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp.npz")
            try:
                np.savez(tmp, text=text, logit_scale=np.float32(scale))
                tmp.replace(path)
            except OSError as exc:  # cache is optional; write failure must not break /identify
                log.warning("could not write vocabulary cache: %s", exc)
                tmp.unlink(missing_ok=True)
            log.info("cached embeddings for %d labels in %s", len(prompts), path.name)
        self._text, self._scale = text, scale
        return text, scale

    def probabilities(self, crop_rgb: np.ndarray) -> np.ndarray:
        text, scale = self._load_or_compute()
        image = l2_normalize(self.image_embedder.embed_images([crop_rgb]))[0]
        return softmax(scale * (text @ image))

    def classify(self, crop_rgb: np.ndarray, top_k: int) -> list[Candidate]:
        probs = self.probabilities(crop_rgb)
        order = np.argsort(-probs, kind="stable")[:top_k]
        return [
            Candidate(
                label_pt=self.vocab[i].label_pt,
                label_en=self.vocab[i].label_en,
                prob=float(min(1.0, max(0.0, probs[i]))),
            )
            for i in order
        ]
