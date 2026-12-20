"""Contrato do golden set (seção 3.3): manifesto de vídeos + queries anotadas."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from ctrlf.schemas.primitives import StrictModel

VIDEO_COLUMNS = ("video_key", "source", "ref", "license", "sha256", "duration_s")
SOURCES = {"upload", "youtube", "pexels", "dataset", "own"}
# hashlib.hexdigest() é minúsculo; o --verify compara strings, então maiúsculas falhariam depois.
_SHA256 = re.compile(r"[0-9a-f]{64}")


class VideoEntry(StrictModel):
    video_key: str = Field(min_length=1)
    source: str
    ref: str = Field(min_length=1)
    license: str = Field(min_length=1)
    sha256: str = ""  # vazio até o primeiro download; o --verify exige preenchido
    duration_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_source(self) -> VideoEntry:
        if self.source not in SOURCES:
            raise ValueError(f"source inválido {self.source!r}; use um de {sorted(SOURCES)}")
        if self.sha256 and not _SHA256.fullmatch(self.sha256):
            raise ValueError("sha256 deve ter 64 caracteres hexadecimais minúsculos")
        return self


class Interval(StrictModel):
    video_key: str
    start: float = Field(ge=0)
    end: float

    @model_validator(mode="after")
    def _check_order(self) -> Interval:
        if self.end <= self.start:
            raise ValueError(f"intervalo inválido: start={self.start} >= end={self.end}")
        return self


class GoldenQuery(StrictModel):
    qid: str = Field(min_length=1)
    query: str = Field(min_length=1)
    lang: Literal["pt", "en"]
    type: Literal["visual", "speech", "mixed"]
    relevant: list[Interval] = Field(min_length=1)


def read_videos(path: Path) -> list[VideoEntry]:
    # utf-8-sig: Excel/Bloco de Notas no Windows gravam BOM, que quebraria o cabeçalho.
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != VIDEO_COLUMNS:
            raise ValueError(f"cabeçalho de {path.name} deve ser {','.join(VIDEO_COLUMNS)}")
        return [VideoEntry.model_validate(row) for row in reader]


def iter_queries(path: Path) -> Iterator[tuple[int, GoldenQuery | ValidationError | ValueError]]:
    """Gera ``(nº da linha, query | erro)`` para cada linha não vazia do JSONL."""
    with path.open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield lineno, GoldenQuery.model_validate(json.loads(line))
            except (ValidationError, json.JSONDecodeError) as exc:
                yield lineno, exc


def load_queries(path: Path) -> list[GoldenQuery]:
    queries = []
    for lineno, item in iter_queries(path):
        if not isinstance(item, GoldenQuery):
            raise ValueError(f"{path}:{lineno}: {item}")  # noqa: TRY004
        queries.append(item)
    return queries
