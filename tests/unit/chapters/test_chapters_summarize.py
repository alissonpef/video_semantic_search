"""Rotulagem de capítulos: uma chamada LLM por vídeo, validação, 1 retry e fallback heurístico."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest

from ctrlf.chapters.heuristic import first_sentences, heuristic_title, tfidf_top_terms
from ctrlf.chapters.segment import ChapterSpan
from ctrlf.chapters.summarize import (
    LLM_TIMEOUT_S,
    RESPONSE_SCHEMA,
    TRANSCRIPT_MAX_CHARS,
    ChapterInput,
    build_prompt,
    label_chapters,
)
from ctrlf.schemas.chapters import Chapter
from ctrlf.vlm.base import VLMError, VLMUnavailable


@dataclass
class StubResult:
    data: dict[str, Any]
    provider: str
    warnings: list[str] = field(default_factory=list)


class StubChain:
    """Mesma interface de ``ctrlf.vlm.get_vlm_chain()``; devolve/levanta as respostas em ordem."""

    def __init__(self, *responses: Any, provider: str = "ollama") -> None:
        self.responses = list(responses)
        self.provider = provider
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: Sequence[bytes] = (),
        *,
        cloud_allowed: bool = False,
        timeout_s: float = 60.0,
    ) -> StubResult:
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "cloud_allowed": cloud_allowed,
                "timeout_s": timeout_s,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return StubResult(item, self.provider)


INPUTS = [
    ChapterInput(
        ChapterSpan(0, 0.0, 120.0),
        "Hoje vamos falar sobre gradiente descendente. O gradiente aponta a direção. "
        "A taxa de aprendizado controla o passo do gradiente.",
    ),
    ChapterInput(
        ChapterSpan(1, 120.0, 300.0),
        "Overfitting acontece quando o modelo decora os dados. Regularização ajuda. Fim.",
    ),
    ChapterInput(ChapterSpan(2, 300.0, 400.0), "", ["car", "person", "dog"]),
]

GOOD = {
    "chapters": [
        {"idx": 0, "title": "Gradiente descendente", "summary": "Como o gradiente funciona."},
        {"idx": 1, "title": "Overfitting", "summary": "Quando o modelo decora."},
        {"idx": 2, "title": "Rua", "summary": "Carros e pessoas."},
    ]
}


def _assert_valid(chapters: list[Chapter]) -> None:
    for c in chapters:
        Chapter.model_validate(c.model_dump())
        assert len(c.title) <= 60 and len(c.summary) <= 300 and len(c.keywords) <= 8


def test_chapters_fallback_heuristic() -> None:
    """Sem LLM (cadeia indisponível) ⇒ títulos TF-IDF / "Cena: ", resumo = 2 primeiras frases."""
    chain = StubChain(VLMUnavailable("ollama: conexão recusada"))
    result = label_chapters(INPUTS, chain)
    assert result.source == "heuristic" and len(chain.calls) == 1
    c0, c1, c2 = result.chapters
    assert {c.source for c in result.chapters} == {"heuristic"}
    assert c0.title.lower().startswith("gradiente")  # termo mais frequente e exclusivo
    assert (
        c0.summary == "Hoje vamos falar sobre gradiente descendente. O gradiente aponta a direção."
    )
    assert (
        c1.summary == "Overfitting acontece quando o modelo decora os dados. Regularização ajuda."
    )
    assert c2.title == "Cena: car, person" and c2.keywords == []
    assert [(c.idx, c.t_start, c.t_end) for c in result.chapters] == [
        (0, 0.0, 120.0),
        (1, 120.0, 300.0),
        (2, 300.0, 400.0),
    ]
    _assert_valid(result.chapters)
    # sem cadeia nenhuma (provider_chain=["none"]) também cai no heurístico, sem chamadas
    assert label_chapters(INPUTS, None).source == "heuristic"


def test_llm_labels_with_single_call_per_video() -> None:
    chain = StubChain(GOOD)
    result = label_chapters(INPUTS, chain, cloud_allowed=False)
    assert len(chain.calls) == 1 and result.llm_calls == 1
    assert result.source == "llm:ollama"
    assert [c.title for c in result.chapters] == ["Gradiente descendente", "Overfitting", "Rua"]
    assert all(c.source == "llm:ollama" for c in result.chapters)
    assert result.chapters[0].keywords  # TF-IDF também alimenta keywords no caminho LLM
    assert chain.calls[0]["schema"] == RESPONSE_SCHEMA and chain.calls[0]["cloud_allowed"] is False
    _assert_valid(result.chapters)


def test_invalid_response_is_retried_once_then_succeeds() -> None:
    too_long = {"chapters": [{**c, "title": "x" * 61} for c in GOOD["chapters"]]}
    chain = StubChain(too_long, GOOD, provider="gemini")
    result = label_chapters(INPUTS, chain, cloud_allowed=True)
    assert len(chain.calls) == 2 and result.source == "llm:gemini"
    assert chain.calls[1]["cloud_allowed"] is True


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"chapters": GOOD["chapters"][:2]},  # faltou um idx
        {"chapters": [*GOOD["chapters"], GOOD["chapters"][0]]},  # idx repetido
        {"chapters": [{"idx": 0, "title": "", "summary": "s"}]},
    ],
)
def test_two_invalid_responses_fall_back_to_heuristic(bad: dict[str, Any]) -> None:
    chain = StubChain(bad, bad)
    result = label_chapters(INPUTS, chain)
    assert len(chain.calls) == 2 and result.source == "heuristic"
    assert any("resposta inválida" in w for w in result.warnings)


def test_provider_error_counts_as_a_failed_attempt() -> None:
    chain = StubChain(VLMError("timeout"), GOOD)
    assert label_chapters(INPUTS, chain).source == "llm:ollama" and len(chain.calls) == 2


def test_prompt_truncates_transcript_and_includes_classes() -> None:
    long = ChapterInput(ChapterSpan(0, 0, 60), "palavra " * 1000, ["cup", "car", "dog", "cat"])
    prompt = build_prompt([long])
    assert ("palavra " * 1000)[:TRANSCRIPT_MAX_CHARS] in prompt
    assert ("palavra " * 1000)[: TRANSCRIPT_MAX_CHARS + 8] not in prompt
    assert '"cup", "car", "dog"' in prompt and '"cat"' not in prompt


def test_heuristic_helpers() -> None:
    terms = tfidf_top_terms(["o gato e o gato e o cachorro", "the car and the car"], 3)
    assert terms == [["gato", "cachorro"], ["car"]]  # stopwords PT/EN removidas
    assert heuristic_title([], [], 3) == "Capítulo 4"
    assert len(heuristic_title(["a" * 40, "b" * 40], [], 0)) <= 60
    assert first_sentences("Um. Dois! Três?") == "Um. Dois!"
    assert len(first_sentences("palavra " * 100)) <= 300


def test_chapters_llm_call_gets_its_own_long_timeout() -> None:
    """O orçamento padrão da cadeia (60 s) é curto para 15 capítulos em CPU."""

    chain = StubChain(GOOD)
    label_chapters(INPUTS, chain)
    assert chain.calls[0]["timeout_s"] == LLM_TIMEOUT_S >= 300.0
