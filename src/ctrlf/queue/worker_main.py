"""Entrypoint do worker: um único processo RQ, concorrência 1 (serializa o uso de GPU)."""

from __future__ import annotations

import logging

from redis import Redis
from rq import Queue, Worker

from ctrlf.config import get_settings
from ctrlf.logging import configure_logging
from ctrlf.queue.tasks import on_work_horse_killed

QUEUE_NAMES = ("index", "chapters")  # ordem de prioridade (PRD 5.10)
log = logging.getLogger(__name__)


def main() -> None:
    configure_logging()
    settings = get_settings()
    connection = Redis.from_url(settings.redis_url)
    queues = [Queue(name, connection=connection) for name in QUEUE_NAMES]
    log.info("worker iniciado (perfil=%s, filas=%s)", settings.profile, ",".join(QUEUE_NAMES))
    worker = Worker(queues, connection=connection, work_horse_killed_handler=on_work_horse_killed)
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
