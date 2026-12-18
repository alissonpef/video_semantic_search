"""Progresso de jobs: grava no SQLite e publica eventos (pub/sub), com throttle (PRD 5.7)."""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from ctrlf.db.repo import JobRepo, global_progress
from ctrlf.schemas.jobs import TERMINAL_STATUSES, JobStatus, Stage

log = logging.getLogger(__name__)

MAX_EVENTS_PER_SECOND = 2.0
CHANNEL_PREFIX = "job:"


def channel(job_id: str) -> str:
    return f"{CHANNEL_PREFIX}{job_id}"


class EventBus(Protocol):
    def publish(self, job_id: str, event: str, data: dict[str, Any]) -> None: ...

    def subscribe(self, job_id: str) -> Subscription: ...


class Subscription(Protocol):
    def get(self, timeout: float) -> tuple[str, dict[str, Any]] | None: ...

    def close(self) -> None: ...


class InMemoryBus:
    """Barramento em processo (testes e execução inline)."""

    def __init__(self) -> None:
        self._subs: dict[str, list[queue.Queue[tuple[str, dict[str, Any]]]]] = defaultdict(list)
        self._lock = threading.Lock()
        self.published: list[tuple[str, str, dict[str, Any]]] = []

    def publish(self, job_id: str, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            self.published.append((job_id, event, data))
            targets = list(self._subs[job_id])
        for q in targets:
            q.put((event, data))

    def subscribe(self, job_id: str) -> Subscription:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        with self._lock:
            self._subs[job_id].append(q)
        bus = self

        class _Sub:
            def get(self, timeout: float) -> tuple[str, dict[str, Any]] | None:
                try:
                    return q.get(timeout=timeout)
                except queue.Empty:
                    return None

            def close(self) -> None:
                with bus._lock:
                    if q in bus._subs[job_id]:
                        bus._subs[job_id].remove(q)

        return _Sub()


class RedisBus:
    """Pub/sub no canal ``job:{job_id}``; a mensagem é ``{"event": ..., "data": {...}}``."""

    def __init__(self, redis_client: Any) -> None:
        self.redis = redis_client

    def publish(self, job_id: str, event: str, data: dict[str, Any]) -> None:
        try:
            self.redis.publish(channel(job_id), json.dumps({"event": event, "data": data}))
        except Exception as exc:  # noqa: BLE001 - falha no Redis não interrompe o job
            log.warning("falha ao publicar evento do job %s: %s", job_id, exc)

    def subscribe(self, job_id: str) -> Subscription:
        pubsub = self.redis.pubsub(ignore_subscribe_messages=True)
        pubsub.subscribe(channel(job_id))

        class _Sub:
            def get(self, timeout: float) -> tuple[str, dict[str, Any]] | None:
                msg = pubsub.get_message(timeout=timeout)
                if not msg:
                    return None
                payload = json.loads(msg["data"])
                return payload["event"], payload["data"]

            def close(self) -> None:
                with contextlib.suppress(Exception):
                    pubsub.close()

        return _Sub()


class ProgressReporter:
    """Atualiza ``jobs`` e publica no barramento. No máximo 2 eventos/s; transições sempre."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        jobs: JobRepo,
        bus: EventBus | None,
        job_id: str,
        video_id: str,
        active_stages: Sequence[Stage],
        done: Sequence[Stage] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.jobs, self.bus = jobs, bus
        self.job_id, self.video_id = job_id, video_id
        self.active = list(active_stages)
        self.done: list[Stage] = list(done)
        self.clock = clock
        self.stage: Stage | None = None
        self._last_emit = float("-inf")
        self._t0 = clock()

    def _payload(self, status: JobStatus, stage_p: float, message: str | None) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": status.value,
            "stage": self.stage.value if self.stage else None,
            "progress": round(global_progress(self.active, self.done, self.stage, stage_p), 4),
            "stage_progress": round(stage_p, 4),
            "message": message,
        }

    def current_progress(self) -> float:
        return round(global_progress(self.active, self.done, self.stage, 0.0), 4)

    def _emit(self, stage_p: float, message: str | None, *, force: bool) -> None:
        now = self.clock()
        if not force and now - self._last_emit < 1.0 / MAX_EVENTS_PER_SECOND:
            return
        self._last_emit = now
        data = self._payload(JobStatus.RUNNING, stage_p, message)
        self.jobs.set_progress(
            self.job_id,
            stage=self.stage,
            stage_progress=stage_p,
            progress=data["progress"],
            message=message,
        )
        elapsed = now - self._t0
        min_eta_progress = 0.02
        if min_eta_progress < data["progress"] < 1.0 and elapsed > 1.0:
            self.jobs.merge_metrics(
                self.job_id,
                {"eta_seconds": round(elapsed * (1 - data["progress"]) / data["progress"], 1)},
            )
        if self.bus:
            self.bus.publish(self.job_id, "progress", data)

    def begin_stage(self, stage: Stage, message: str | None = None) -> None:
        self.stage = stage
        self._emit(0.0, message or stage.value, force=True)

    def update(self, stage_progress: float, message: str | None = None) -> None:
        """Chamado pelos estágios (``ctx.progress``); respeita o throttle."""
        self._emit(min(max(stage_progress, 0.0), 1.0), message, force=False)

    def end_stage(self, stage: Stage, seconds: float) -> None:
        self.jobs.mark_stage_done(self.job_id, stage, seconds)
        self.done.append(stage)
        self._emit(1.0, f"{stage.value} concluído", force=True)

    def finish(self, status: JobStatus) -> None:
        if status not in TERMINAL_STATUSES:
            raise ValueError("Cannot finish a job with a nonterminal status")
        if self.bus:
            self.bus.publish(
                self.job_id,
                "done",
                {
                    "job_id": self.job_id,
                    "status": status.value,
                    "progress": 1.0 if status is JobStatus.SUCCEEDED else self.current_progress(),
                },
            )
