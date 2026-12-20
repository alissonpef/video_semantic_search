"""Lazily created API services (queue, event bus, Chroma, search).

Lazy creation keeps ``/health`` and read routes working even when Redis or Chroma is down;
tests inject fakes via the constructor.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from redis import Redis

from ctrlf.config import Settings
from ctrlf.embed import get_image_embedder, get_speech_embedder, get_visual_text_embedder
from ctrlf.index.chroma_store import ChromaStore, make_client
from ctrlf.queue.client import QueueClient, RqQueue
from ctrlf.queue.progress import EventBus, RedisBus
from ctrlf.search.service import SearchService

log = logging.getLogger(__name__)
T = TypeVar("T")


class Services:
    def __init__(
        self,
        settings: Settings,
        *,
        queue: QueueClient | None = None,
        bus: EventBus | None = None,
        store: ChromaStore | None = None,
        search: SearchService | None = None,
    ) -> None:
        self.settings = settings
        self._queue = queue
        self._bus = bus
        self._store = store
        self._search = search
        self._lock = threading.RLock()
        self._extra: dict[str, Any] = {}

    def get(self, name: str, factory: Callable[[], T]) -> T:
        """Extra service created on demand and cached by name (e.g., ``"vlm_chain"``)."""
        with self._lock:
            if name not in self._extra:
                self._extra[name] = factory()
            return self._extra[name]  # type: ignore[no-any-return]

    def put(self, name: str, value: Any) -> None:
        """Inject an extra service (tests)."""
        with self._lock:
            self._extra[name] = value

    @property
    def queue(self) -> QueueClient:
        with self._lock:
            if self._queue is None:
                self._queue = RqQueue(self.settings.redis_url)
            return self._queue

    @property
    def bus(self) -> EventBus:
        with self._lock:
            if self._bus is None:
                self._bus = RedisBus(Redis.from_url(self.settings.redis_url))
            return self._bus

    @property
    def store(self) -> ChromaStore:
        with self._lock:
            if self._store is None:
                self._store = ChromaStore(
                    make_client(self.settings),
                    get_image_embedder(self.settings).slug,
                    get_speech_embedder(self.settings).slug,
                )
            return self._store

    @property
    def search(self) -> SearchService:
        with self._lock:
            if self._search is None:
                self._search = SearchService(
                    self.settings,
                    self.store,
                    get_visual_text_embedder(self.settings),
                    get_speech_embedder(self.settings, device="cpu"),  # API always uses CPU
                )
            return self._search

    def warm_up(self) -> None:
        """Preload text models so the first search avoids model loading latency."""
        try:
            service: Any = self.search
            service.visual_text.embed_text(["warm up"])
            service.speech.embed_queries(["warm up"])
        except Exception:  # noqa: BLE001 - background warm-up must not crash the thread
            log.warning("search warm-up failed; the first request will load the models")
