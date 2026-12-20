"""Hugging Face model loading preferring the local cache."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)


def prefer_local[T](load: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Pinned revisions are immutable: try the local cache before querying the Hub.

    Avoids network round-trips on every load (the Hub frequently returns 429 and the worker must
    run offline after the first download). Falls back to downloading if missing from cache.
    """
    try:
        return load(*args, local_files_only=True, **kwargs)
    except (OSError, ValueError) as exc:
        log.info("model missing from local cache (%s); downloading from Hub", type(exc).__name__)
        return load(*args, **kwargs)
