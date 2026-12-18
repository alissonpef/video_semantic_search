"""Prompts PT-BR e JSON schemas dos usos de VLM (PRD 5.13, passo 6)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

OTHER_PREFIX = "outro:"

IDENTIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label_pt": {"type": "string", "description": "rótulo escolhido, em português"},
        "picked_from_candidates": {"type": "boolean"},
        "self_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "rationale": {"type": "string", "description": "justificativa curta (até 200 caracteres)"},
    },
    "required": ["label_pt", "picked_from_candidates", "self_confidence", "rationale"],
    "additionalProperties": False,
}


def identify_prompt(candidates: Sequence[str]) -> str:
    """Pede ao VLM que escolha UM candidato do top-K ou responda ``"outro: <rótulo>"``."""
    listed = "\n".join(f"{i}. {label}" for i, label in enumerate(candidates, start=1))
    return (
        "Você vê o recorte de um quadro de vídeo com um objeto em destaque.\n"
        "Um classificador sugeriu estes rótulos, do mais provável ao menos provável:\n"
        f"{listed}\n\n"
        "Escolha exatamente UM rótulo da lista que descreva o objeto principal do recorte, "
        "copiando o texto do rótulo sem alterações. Se nenhum servir, responda "
        f'"{OTHER_PREFIX} <rótulo curto em português>".\n'
        'Não identifique pessoas: se for uma pessoa, responda apenas "pessoa".\n'
        "Responda somente com JSON com as chaves: label_pt (texto), picked_from_candidates "
        "(true se o rótulo veio da lista), self_confidence (número de 0 a 1, sua confiança) "
        "e rationale (justificativa curta, até 200 caracteres)."
    )
