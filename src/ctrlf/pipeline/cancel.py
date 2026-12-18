"""Cancelamento cooperativo de jobs de indexação (RF-27) e limpeza do que o job gravou.

Semântica (docs/adr/, D-ADR-15): o job vai para ``cancelled`` e o vídeo
para ``failed``; os dados derivados (embeddings no Chroma, linhas de cenas/frames/fala/detecções/
capítulos, miniaturas e recortes) são descartados, porque um job cancelado não pode ser retomado
(``POST /jobs/{id}:retry`` só aceita ``failed``) e os hits parciais apareceriam na busca. O arquivo
de vídeo e a linha em ``videos`` ficam: ``DELETE /videos/{id}`` remove tudo.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from collections.abc import Callable
from typing import Any

from ctrlf.config import Settings
from ctrlf.db.repo_job_control import JobControl

log = logging.getLogger(__name__)

CHECK_INTERVAL_S = 0.5
DERIVED_TABLES = (
    "speech_windows",
    "transcript_segments",
    "detections",
    "tracks",
    "chapters",
    "frames",
    "scenes",
)


class JobCancelled(Exception):
    """Levantada dentro do estágio quando o job foi cancelado (verificada em ``ctx.progress``)."""


class CancelToken:
    """Consulta o status do job no SQLite, no máximo a cada ``interval_s`` (exceto ``force``)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        interval_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.control = JobControl(conn)
        self.job_id = job_id
        self.interval_s = CHECK_INTERVAL_S if interval_s is None else interval_s
        self.clock = clock
        self._last = float("-inf")

    def raise_if_cancelled(self, *, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last < self.interval_s:
            return
        self._last = now
        if self.control.is_cancelled(self.job_id):
            raise JobCancelled(self.job_id)


def discard_derived(
    settings: Settings, store: Any, conn: sqlite3.Connection, video_id: str
) -> None:
    """Remove o que a indexação gravou, mantendo o vídeo. Idempotente; Chroma fora não bloqueia."""
    try:
        store.delete_video(video_id)
    except Exception:  # Chroma fora não impede cancelar job
        log.exception("falha ao limpar embeddings do job cancelado", extra={"video_id": video_id})
    for table in DERIVED_TABLES:  # nomes fixos (não vêm do usuário)
        conn.execute(f"DELETE FROM {table} WHERE video_id=?", (video_id,))  # noqa: S608
    conn.commit()
    shutil.rmtree(settings.thumbs_dir / video_id, ignore_errors=True)
    shutil.rmtree(settings.crops_dir / video_id, ignore_errors=True)
