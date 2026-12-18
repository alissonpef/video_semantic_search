"""Carregamento de modelos do Hugging Face preferindo o cache local."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)


def prefer_local[T](load: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Revisões fixadas são imutáveis: tenta o cache antes de consultar o Hub.

    Evita idas à rede a cada carga (o Hub responde 429 com frequência e o worker deve funcionar
    offline depois do primeiro download). Se o cache não tem os arquivos, baixa normalmente.
    """
    try:
        return load(*args, local_files_only=True, **kwargs)
    except (OSError, ValueError) as exc:
        log.info("modelo ausente do cache local (%s); baixando do Hub", type(exc).__name__)
        return load(*args, **kwargs)
