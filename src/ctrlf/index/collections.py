"""Nomes de coleções Chroma (PRD 5.8): o slug do modelo faz parte do nome."""

from __future__ import annotations

import re

# Regras de nome do Chroma: 3-512 chars, [a-zA-Z0-9._-], começa e termina com alfanumérico,
# sem ".." e que não seja um IPv4.
_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]$")
_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

VISUAL_PREFIX = "visual_frames"
SCENES_PREFIX = "scenes"
SPEECH_PREFIX = "speech_segments"


def slugify(model_id: str) -> str:
    """``org/Nome_Do.Modelo`` → ``nome-do-modelo``."""
    slug = re.sub(r"[^a-z0-9]+", "-", model_id.lower().split("/")[-1]).strip("-")
    return slug or "model"


def is_valid_collection_name(name: str) -> bool:
    return bool(_NAME_RE.match(name)) and ".." not in name and not _IPV4_RE.match(name)


def collection_name(prefix: str, model_slug: str) -> str:
    name = f"{prefix}__{model_slug}"
    if not is_valid_collection_name(name):
        raise ValueError(f"nome de coleção inválido para o Chroma: {name!r}")
    return name
