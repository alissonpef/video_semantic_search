"""R-06 / PRD 5.10: cada estágio com modelo descarrega o seu modelo ao terminar (pico de VRAM =
máximo entre estágios, não a soma). Verificado com fakes que contam ``unload``."""

from __future__ import annotations

import shutil
import sqlite3
from collections import Counter
from typing import Any

import pytest

from ctrlf.pipeline.index_video import execute
from ctrlf.pipeline.stages import Models, Runtime
from ctrlf.schemas.jobs import JobStatus
from tests.integration.conftest import enqueue

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


class Spy:
    """Proxy que registra quantos modelos foram criados e descarregados, por tipo."""

    def __init__(self, inner: Any, kind: str, log: Counter[str]) -> None:
        self._inner, self._kind, self._log = inner, kind, log
        log[f"{kind}.load"] += 1

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def unload(self) -> None:
        self._log[f"{self._kind}.unload"] += 1
        self._inner.unload()


class SpyModels(Models):
    def __init__(self, settings, log: Counter[str]) -> None:  # type: ignore[no-untyped-def]
        super().__init__(settings)
        self.log = log

    def image_embedder(self):  # type: ignore[no-untyped-def]
        return Spy(super().image_embedder(), "visual_embed", self.log)

    def asr(self):  # type: ignore[no-untyped-def]
        inner = super().asr()
        return None if inner is None else Spy(inner, "transcribe", self.log)

    def speech_embedder(self):  # type: ignore[no-untyped-def]
        return Spy(super().speech_embedder(), "speech_index", self.log)

    def detector(self):  # type: ignore[no-untyped-def]
        return Spy(super().detector(), "detect_track", self.log)


def test_every_model_stage_unloads_its_model(rt: Runtime, db: sqlite3.Connection) -> None:
    log: Counter[str] = Counter()
    rt.models = SpyModels(rt.settings, log)
    task, _ = enqueue(rt.settings, db)
    task = task.model_copy(
        update={"options": task.options.model_copy(update={"detect_track": True})}
    )
    assert execute(rt, task, db) is JobStatus.SUCCEEDED
    for stage in ("visual_embed", "transcribe", "speech_index", "detect_track"):
        assert log[f"{stage}.load"] == 1, (stage, log)
        assert log[f"{stage}.unload"] == log[f"{stage}.load"], (stage, log)
