"""Cliente da fila: ``RqQueue`` (produção) e ``InlineQueue`` (testes, sem Redis)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, Protocol

from ctrlf.schemas.tasks import ChaptersTask, IndexVideoTask

TASK_PATH = "ctrlf.queue.tasks.run_index_video"
FAILURE_CALLBACK_PATH = "ctrlf.queue.tasks.on_index_failure"
JOB_TIMEOUT = "2h"
RESULT_TTL_S = 86_400
FAILURE_TTL_S = 7 * 86_400
CHAPTERS_TASK_PATH = "ctrlf.queue.tasks.run_chapters_task"
CHAPTERS_FAILURE_CALLBACK_PATH = "ctrlf.queue.tasks.on_chapters_failure"
CHAPTERS_JOB_TIMEOUT = "30m"


class QueueClient(Protocol):
    def enqueue_index(self, task: IndexVideoTask) -> str:
        """Enfileira a indexação e devolve o id do job no RQ."""
        ...

    def enqueue_chapters(self, task: ChaptersTask) -> str:
        """Enfileira a (re)geração de capítulos na fila ``chapters`` (RF-21)."""
        ...


class RqQueue:
    """Fila ``index`` do RQ. O retry automático (só do download) fica dentro do executor."""

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url

    def _queue(self, name: str) -> Any:
        from redis import Redis  # noqa: PLC0415
        from rq import Queue  # noqa: PLC0415

        return Queue(name, connection=Redis.from_url(self.redis_url))

    def enqueue_index(self, task: IndexVideoTask) -> str:
        from rq import Callback  # noqa: PLC0415

        rq_id = f"{task.job_id}-{uuid.uuid4().hex[:6]}"  # um id por tentativa (retry reenfileira)
        job = self._queue("index").enqueue(
            TASK_PATH,
            task.model_dump_json(),
            job_id=rq_id,
            job_timeout=JOB_TIMEOUT,
            result_ttl=RESULT_TTL_S,
            failure_ttl=FAILURE_TTL_S,
            # Timeout/worker morto: o executor não registra o desfecho; o callback marca failed.
            on_failure=Callback(FAILURE_CALLBACK_PATH),
        )
        return str(job.id)

    def cancel(self, rq_job_id: str) -> bool:
        """Remove da fila um job ainda não iniciado (RF-27). Iniciado/inexistente: False."""
        from redis import Redis  # noqa: PLC0415
        from rq.exceptions import InvalidJobOperation, NoSuchJobError  # noqa: PLC0415
        from rq.job import Job, JobStatus  # noqa: PLC0415

        waiting = {JobStatus.QUEUED, JobStatus.DEFERRED, JobStatus.SCHEDULED}
        try:
            job = Job.fetch(rq_job_id, connection=Redis.from_url(self.redis_url))
            if job.get_status() not in waiting:
                return False
            job.cancel()
        except (NoSuchJobError, InvalidJobOperation):
            return False
        return True

    def enqueue_chapters(self, task: ChaptersTask) -> str:
        from rq import Callback  # noqa: PLC0415

        job = self._queue("chapters").enqueue(
            CHAPTERS_TASK_PATH,
            task.model_dump_json(),
            job_id=f"{task.job_id}-{uuid.uuid4().hex[:6]}",
            job_timeout=CHAPTERS_JOB_TIMEOUT,
            result_ttl=RESULT_TTL_S,
            failure_ttl=FAILURE_TTL_S,
            on_failure=Callback(CHAPTERS_FAILURE_CALLBACK_PATH),
        )
        return str(job.id)


class InlineQueue:
    """Guarda as tasks; ``run_pending`` as executa de forma síncrona com o ``runner`` dado."""

    def __init__(
        self,
        runner: Callable[[IndexVideoTask], object] | None = None,
        chapters_runner: Callable[[ChaptersTask], object] | None = None,
    ) -> None:
        self.tasks: list[IndexVideoTask] = []
        self.runner = runner
        self.chapter_tasks: list[ChaptersTask] = []
        self.chapters_runner = chapters_runner
        self._seq = 0
        self._rq_ids: dict[str, IndexVideoTask] = {}

    def enqueue_index(self, task: IndexVideoTask) -> str:
        self.tasks.append(task)
        self._seq += 1
        self._rq_ids[f"inline-{self._seq}"] = task
        return f"inline-{self._seq}"

    def cancel(self, rq_job_id: str) -> bool:
        task = self._rq_ids.pop(rq_job_id, None)
        if task is None or task not in self.tasks:
            return False
        self.tasks.remove(task)
        return True

    def enqueue_chapters(self, task: ChaptersTask) -> str:
        self.chapter_tasks.append(task)
        return f"inline-chapters-{len(self.chapter_tasks)}"

    def run_pending(self) -> int:
        pending, self.tasks = self.tasks, []
        if self.runner:
            for task in pending:
                self.runner(task)
        chapters, self.chapter_tasks = self.chapter_tasks, []
        if self.chapters_runner:
            for chapters_task in chapters:
                self.chapters_runner(chapters_task)
        return len(pending) + len(chapters)
