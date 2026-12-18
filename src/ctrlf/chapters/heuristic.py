"""Rótulos sem LLM (PRD 5.12, item 5): TF-IDF com stopwords PT/EN e primeiras frases."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

TITLE_MAX = 60
SUMMARY_MAX = 300
N_TITLE_TERMS = 3
N_KEYWORDS = 5
NO_SPEECH_SUMMARY = "Trecho sem fala."

_WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

STOPWORDS_PT = frozenset(
    [
        "a",
        "à",
        "às",
        "ao",
        "aos",
        "aquela",
        "aquelas",
        "aquele",
        "aqueles",
        "aquilo",
        "as",
        "até",
        "com",
        "como",
        "da",
        "das",
        "de",
        "dela",
        "delas",
        "dele",
        "deles",
        "depois",
        "do",
        "dos",
        "e",
        "é",
        "ela",
        "elas",
        "ele",
        "eles",
        "em",
        "entre",
        "era",
        "eram",
        "essa",
        "essas",
        "esse",
        "esses",
        "esta",
        "está",
        "estão",
        "estas",
        "este",
        "estes",
        "eu",
        "foi",
        "foram",
        "há",
        "isso",
        "isto",
        "já",
        "la",
        "lá",
        "lhe",
        "lhes",
        "mais",
        "mas",
        "me",
        "mesmo",
        "meu",
        "meus",
        "minha",
        "minhas",
        "muito",
        "muita",
        "muitos",
        "muitas",
        "na",
        "nas",
        "não",
        "nem",
        "no",
        "nos",
        "nós",
        "nossa",
        "nossas",
        "nosso",
        "nossos",
        "num",
        "numa",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelas",
        "pelo",
        "pelos",
        "por",
        "porque",
        "qual",
        "quando",
        "que",
        "quem",
        "se",
        "sem",
        "ser",
        "seu",
        "seus",
        "só",
        "sua",
        "suas",
        "também",
        "te",
        "tem",
        "têm",
        "tinha",
        "um",
        "uma",
        "umas",
        "uns",
        "você",
        "vocês",
        "vai",
        "vamos",
        "vou",
        "então",
        "aqui",
        "ali",
        "agora",
        "assim",
        "bem",
        "bom",
        "boa",
        "coisa",
        "coisas",
        "cada",
        "onde",
        "ainda",
        "estar",
        "estou",
        "estamos",
        "fazer",
        "faz",
        "fazendo",
        "feito",
        "pode",
        "podem",
        "poder",
        "pra",
        "pro",
        "tá",
        "tô",
        "né",
        "ter",
        "tenho",
        "temos",
        "sobre",
        "outro",
        "outra",
        "outros",
        "outras",
        "todo",
        "toda",
        "todos",
        "todas",
        "tudo",
        "nada",
        "algo",
        "alguém",
        "alguma",
        "algum",
        "hoje",
        "sim",
        "tipo",
        "gente",
        "aí",
        "daí",
        "dessa",
        "desse",
        "desta",
        "deste",
        "nessa",
        "nesse",
        "nesta",
        "neste",
        "dessa",
        "essa",
        "seja",
        "sendo",
        "sido",
        "sei",
        "acho",
        "vez",
        "vezes",
        "ver",
        "veja",
        "olha",
    ]
)
STOPWORDS_EN = frozenset(
    [
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "any",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "have",
        "him",
        "his",
        "how",
        "its",
        "may",
        "new",
        "now",
        "old",
        "see",
        "two",
        "who",
        "did",
        "does",
        "doing",
        "done",
        "get",
        "got",
        "just",
        "let",
        "like",
        "make",
        "made",
        "many",
        "much",
        "more",
        "most",
        "also",
        "than",
        "that",
        "this",
        "these",
        "those",
        "then",
        "them",
        "they",
        "their",
        "there",
        "here",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
        "could",
        "should",
        "will",
        "shall",
        "about",
        "after",
        "again",
        "against",
        "before",
        "being",
        "below",
        "between",
        "both",
        "down",
        "during",
        "each",
        "few",
        "from",
        "further",
        "into",
        "itself",
        "only",
        "other",
        "over",
        "same",
        "some",
        "such",
        "through",
        "under",
        "until",
        "very",
        "your",
        "yours",
        "yourself",
        "been",
        "were",
        "what's",
        "it's",
        "i'm",
        "don't",
        "okay",
        "yeah",
        "gonna",
        "want",
        "know",
        "going",
        "really",
        "right",
        "well",
        "think",
        "thing",
        "things",
        "something",
    ]
)
STOPWORDS = STOPWORDS_PT | STOPWORDS_EN


@dataclass(frozen=True)
class HeuristicLabel:
    title: str
    summary: str
    keywords: list[str]


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def tfidf_top_terms(docs: Sequence[str], k: int) -> list[list[str]]:
    """Top-``k`` termos por documento (tf normalizado x idf suavizado); desempate alfabético."""
    tokens = [tokenize(d) for d in docs]
    df = Counter(term for toks in tokens for term in set(toks))
    n = len(docs)
    out: list[list[str]] = []
    for toks in tokens:
        if not toks:
            out.append([])
            continue
        tf = Counter(toks)
        scores = {t: (c / len(toks)) * (math.log((1 + n) / (1 + df[t])) + 1) for t, c in tf.items()}
        out.append([t for t, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]])
    return out


def truncate(text: str, limit: int) -> str:
    """Corta em fronteira de palavra e acrescenta "…" quando passa de ``limit``."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0] or text[: limit - 1]
    return cut.rstrip(" ,;:") + "…"


def first_sentences(text: str, n: int = 2, limit: int = SUMMARY_MAX) -> str:
    sentences = [s for s in _SENTENCE_END.split(" ".join(text.split())) if s]
    return truncate(" ".join(sentences[:n]), limit)


def heuristic_title(terms: Sequence[str], classes: Sequence[str], idx: int) -> str:
    if terms:
        title = ", ".join(terms[:N_TITLE_TERMS])
        return truncate(title[:1].upper() + title[1:], TITLE_MAX)
    if classes:
        return truncate("Cena: " + ", ".join(classes[:2]), TITLE_MAX)
    return f"Capítulo {idx + 1}"


def heuristic_labels(
    transcripts: Sequence[str], classes: Sequence[Sequence[str]]
) -> list[HeuristicLabel]:
    """Um rótulo por capítulo: título = top-3 TF-IDF (ou "Cena: " + top-2 classes)."""
    terms = tfidf_top_terms(transcripts, N_KEYWORDS)
    labels = []
    for i, (text, top) in enumerate(zip(transcripts, terms, strict=True)):
        summary = first_sentences(text) if text.strip() else NO_SPEECH_SUMMARY
        labels.append(HeuristicLabel(heuristic_title(top, classes[i], i), summary, top))
    return labels
