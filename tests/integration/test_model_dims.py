"""Confirma as dimensões [NV] do PRD com os modelos reais (marcador slow; baixa ~1 GB do HF)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from ctrlf.config import DEFAULT_MODELS_YAML, load_models_config

pytestmark = pytest.mark.slow
CFG = load_models_config(DEFAULT_MODELS_YAML)["cpu"]


def test_siglip2_embedding_is_768d() -> None:
    spec = CFG["visual"]
    model = AutoModel.from_pretrained(spec["hf_id"], revision=spec["revision"]).eval()
    proc = AutoProcessor.from_pretrained(spec["hf_id"], revision=spec["revision"])
    image = Image.fromarray(np.full((240, 320, 3), (220, 0, 0), dtype=np.uint8))
    with torch.no_grad():
        img_in = proc(images=[image], return_tensors="pt")
        txt_in = proc(
            text=["a red circle"], padding="max_length", max_length=64, return_tensors="pt"
        )
        img = model.get_image_features(**img_in)
        txt = model.get_text_features(**txt_in)
    # transformers 5.x devolve um ModelOutput; o embedding projetado fica em pooler_output.
    img = getattr(img, "pooler_output", img)
    txt = getattr(txt, "pooler_output", txt)
    assert img.shape[-1] == 768
    assert txt.shape[-1] == 768


def test_e5_small_embedding_is_384d() -> None:
    spec = CFG["text_speech"]
    tok = AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"])
    model = AutoModel.from_pretrained(spec["hf_id"], revision=spec["revision"]).eval()
    batch = tok(["query: gradiente descendente"], return_tensors="pt", padding=True)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    assert hidden.shape[-1] == 384
