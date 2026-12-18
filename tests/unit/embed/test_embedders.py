from __future__ import annotations

import numpy as np
import pytest

from ctrlf.config import Settings
from ctrlf.embed import (
    MODEL_SLUGS,
    get_image_embedder,
    get_speech_embedder,
    get_visual_text_embedder,
)
from ctrlf.embed.base import ImageEmbedder, SpeechEmbedder, VisualTextEmbedder, l2_normalize
from ctrlf.embed.fake import FakeImageEmbedder, FakeSpeechEmbedder, FakeTextEmbedder
from ctrlf.embed.hub import prefer_local
from ctrlf.index.collections import (
    SCENES_PREFIX,
    SPEECH_PREFIX,
    VISUAL_PREFIX,
    collection_name,
    is_valid_collection_name,
    slugify,
)


def solid(rgb: tuple[int, int, int], h: int = 24, w: int = 32) -> np.ndarray:
    return np.full((h, w, 3), rgb, dtype=np.uint8)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)


def test_l2_normalize_handles_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out[0].tolist() == pytest.approx([0.6, 0.8]) and out[1].tolist() == [0.0, 0.0]
    assert not np.isnan(out).any()


def test_fake_image_embedding_shape_dtype_norm() -> None:
    emb = FakeImageEmbedder().embed_images([solid((220, 0, 0)), solid((0, 0, 220))])
    assert emb.shape == (2, 768) and emb.dtype == np.float32
    assert np.linalg.norm(emb, axis=1) == pytest.approx([1, 1])
    assert not emb[:, 3:].any()


@pytest.mark.parametrize(
    ("query", "winner"),
    [("vermelho", 0), ("red", 0), ("azul", 2), ("Blue", 2), ("verde", 1), ("carro VERMELHA", 0)],
)
def test_fake_text_matches_the_right_color_frame(query: str, winner: int) -> None:
    frames = FakeImageEmbedder().embed_images(
        [solid((220, 0, 0)), solid((0, 180, 0)), solid((0, 0, 220))]
    )
    q = FakeTextEmbedder().embed_text([query])[0]
    sims = frames @ q
    assert int(np.argmax(sims)) == winner and sims[winner] > 0.9
    assert sorted(sims)[-2] < 0.2


def test_fake_text_without_color_is_neutral_not_nan() -> None:
    q = FakeTextEmbedder().embed_text(["cachorro na praia"])
    assert not np.isnan(q).any() and np.linalg.norm(q) == pytest.approx(1)
    frames = FakeImageEmbedder().embed_images([solid((220, 0, 0))])
    assert (frames @ q[0]) == pytest.approx([0.0])


def test_fake_speech_embedder_overlap_ranks_higher() -> None:
    emb = FakeSpeechEmbedder()
    passages = emb.embed_passages(
        ["a taxa de aprendizado controla o passo", "receita de bolo de cenoura"]
    )
    q = emb.embed_queries(["taxa de aprendizado"])[0]
    sims = passages @ q
    assert sims[0] > sims[1] and emb.dim == 384
    assert emb.embed_queries(["aprendizado"])[0] @ emb.embed_queries(["aprendizado"])[
        0
    ] == pytest.approx(1)


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeImageEmbedder(), ImageEmbedder)
    assert isinstance(FakeTextEmbedder(), VisualTextEmbedder)
    assert isinstance(FakeSpeechEmbedder(), SpeechEmbedder)


def test_factories_return_fakes_in_fake_mode(settings: Settings) -> None:
    assert isinstance(get_image_embedder(settings), FakeImageEmbedder)
    assert isinstance(get_visual_text_embedder(settings), FakeTextEmbedder)
    assert isinstance(get_speech_embedder(settings), FakeSpeechEmbedder)


def test_factories_build_real_wrappers_lazily_without_loading() -> None:
    real = Settings(_env_file=None, ctrlf_fake_models=False)
    img = get_image_embedder(real)
    assert img.slug == "siglip2-b16-224" and img.dim == 768
    assert get_speech_embedder(real).slug == "me5-small"
    assert get_visual_text_embedder(real).slug == "siglip2-b16-224"  # nada foi baixado/carregado


# ---------- coleções ----------
def test_collection_names_match_prd() -> None:
    assert collection_name(VISUAL_PREFIX, MODEL_SLUGS["google/siglip2-base-patch16-224"]) == (
        "visual_frames__siglip2-b16-224"
    )
    assert collection_name(SCENES_PREFIX, "siglip2-b16-224") == "scenes__siglip2-b16-224"
    assert collection_name(SPEECH_PREFIX, "me5-small") == "speech_segments__me5-small"


@pytest.mark.parametrize(
    ("name", "ok"),
    [("ab", False), ("abc", True), ("_abc", False), ("abc_", False), ("a..bc", False),
     ("1.2.3.4", False), ("a b c", False), ("visual_frames__x-1.0", True), ("a" * 513, False)],
)  # fmt: skip
def test_collection_name_rules(name: str, ok: bool) -> None:
    assert is_valid_collection_name(name) is ok


def test_slugify_and_invalid_names_rejected() -> None:
    assert slugify("google/SigLIP2_Base.v1") == "siglip2-base-v1"
    assert slugify("///") == "model"
    with pytest.raises(ValueError):
        collection_name("x", "-bad-")


def test_prefer_local_uses_cache_first_then_falls_back() -> None:

    calls: list[dict] = []

    def loader(name: str, **kwargs: object) -> str:
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("não está no cache")
        return f"baixado:{name}"

    assert prefer_local(loader, "m", revision="abc") == "baixado:m"
    assert calls == [{"local_files_only": True, "revision": "abc"}, {"revision": "abc"}]

    calls.clear()
    assert prefer_local(lambda n, **kw: (calls.append(kw), "cache")[1], "m") == "cache"
    assert calls == [{"local_files_only": True}]  # sem rede quando o cache basta


def test_prefer_local_does_not_hide_a_failing_download() -> None:

    def always_fails(name: str, **kwargs: object) -> str:
        raise OSError("sem rede")

    with pytest.raises(OSError, match="sem rede"):
        prefer_local(always_fails, "m")
