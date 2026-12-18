"""Métricas Prometheus da API (``GET /metrics``, PRD 5.7 e 3.4) com um registry por aplicação.

- ``ctrlf_search_latency_seconds{mode}`` (histograma): observado na rota ``/search``.
- ``ctrlf_vlm_requests_total{provider,outcome}`` (contador): observado pela ``VLMChain`` na API
  (desfechos: ``ok``, ``error``, ``rate_limited``, ``skipped``).
- Estado do pipeline lido do SQLite **na hora da coleta**: os jobs terminam no processo do
  worker (outro container), então um contador em memória da API nunca os veria. O SQLite é a
  fonte de verdade compartilhada: ``ctrlf_jobs_total{status}`` (gauge: snapshot de jobs em estado
  terminal; pode diminuir em retry ou ``DELETE``), ``ctrlf_jobs_active{status}``,
  ``ctrlf_videos{status}``, ``ctrlf_stage_seconds{stage}`` (histograma a partir de
  ``jobs.metrics_json``), ``ctrlf_index_rt_factor`` (gauge do último job ``index_video``
  concluído) e o uso persistido de VLM (``vlm_usage``).

Um registry por app (e não o global do ``prometheus_client``) evita "Duplicated timeseries"
quando os testes criam várias aplicações no mesmo processo.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import (
    CounterMetricFamily,
    GaugeMetricFamily,
    HistogramMetricFamily,
)
from prometheus_client.registry import Collector

from ctrlf.db.sqlite import connect
from ctrlf.schemas.jobs import TERMINAL_STATUSES, JobStatus, Stage
from ctrlf.schemas.videos import VideoStatus

log = logging.getLogger(__name__)

SEARCH_BUCKETS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.5, 5.0, 10.0)
STAGE_BUCKETS = (1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0)
ACTIVE_STATUSES = (JobStatus.QUEUED, JobStatus.RUNNING)


def _stage_histogram(rows: list[sqlite3.Row]) -> HistogramMetricFamily:
    family = HistogramMetricFamily(
        "ctrlf_stage_seconds",
        "Duração dos estágios de indexação (jobs.metrics_json.stage_seconds).",
        labels=["stage"],
    )
    samples: dict[str, list[float]] = {}
    for row in rows:
        try:
            seconds = json.loads(row["metrics_json"] or "{}").get("stage_seconds", {})
        except json.JSONDecodeError:
            continue
        for stage, value in seconds.items():
            samples.setdefault(stage, []).append(float(value))
    for stage in (s.value for s in Stage):
        values = samples.get(stage)
        if not values:
            continue
        buckets = [(str(b), float(sum(v <= b for v in values))) for b in STAGE_BUCKETS]
        buckets.append(("+Inf", float(len(values))))
        family.add_metric([stage], buckets, sum_value=sum(values))
    return family


def _last_index_rt_factor(conn: sqlite3.Connection) -> float | None:
    """``index_rt_factor`` do último job ``index_video`` concluído (sem ``download``, RNF-01)."""
    row = conn.execute(
        "SELECT j.metrics_json, v.duration_s"
        " FROM jobs j JOIN videos v ON v.id = j.video_id"
        " WHERE j.kind = 'index_video' AND j.status = ?"
        " ORDER BY j.finished_at DESC, j.rowid DESC LIMIT 1",
        (JobStatus.SUCCEEDED.value,),
    ).fetchone()
    if row is None:
        return None
    try:
        metrics = json.loads(row["metrics_json"] or "{}")
    except json.JSONDecodeError:
        return None
    if isinstance(metrics.get("index_rt_factor"), int | float):
        return float(metrics["index_rt_factor"])
    duration = float(row["duration_s"] or 0.0)
    stages = metrics.get("stage_seconds")
    if duration <= 0 or not isinstance(stages, dict) or not stages:
        return None
    index_s = sum(float(v) for k, v in stages.items() if k != Stage.DOWNLOAD.value)
    return round(index_s / duration, 4)


class SqliteCollector(Collector):
    """Coleta o estado de jobs/vídeos/VLM do SQLite a cada scrape (consultas agregadas)."""

    def __init__(self, open_conn: Callable[[], sqlite3.Connection]) -> None:
        self.open_conn = open_conn

    def collect(self) -> Iterator[Any]:
        try:
            conn = self.open_conn()
        except (sqlite3.Error, OSError) as exc:
            log.warning("métricas: sqlite indisponível: %s", exc)
            return
        try:
            yield from self._families(conn)
        except sqlite3.Error as exc:
            log.warning("métricas: falha ao consultar o sqlite: %s", exc)
        finally:
            conn.close()

    def _families(self, conn: sqlite3.Connection) -> Iterator[Any]:
        by_status = {
            r["status"]: r["n"]
            for r in conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        }
        # Gauge com o nome literal ``ctrlf_jobs_total`` (D-ADR-18): snapshot do SQLite que
        # pode diminuir em retry ou DELETE de vídeo, preservando o nome esperado em A3.4.
        jobs = GaugeMetricFamily(
            "ctrlf_jobs_total",
            "Jobs em estado terminal no SQLite por status (snapshot; diminui em retry/DELETE).",
            labels=["status"],
        )
        for status in sorted(TERMINAL_STATUSES, key=lambda s: s.value):
            jobs.add_metric([status.value], float(by_status.get(status.value, 0)))
        yield jobs
        active = GaugeMetricFamily(
            "ctrlf_jobs_active", "Jobs na fila ou em execução.", labels=["status"]
        )
        for status in ACTIVE_STATUSES:
            active.add_metric([status.value], float(by_status.get(status.value, 0)))
        yield active

        videos = {
            r["status"]: r["n"]
            for r in conn.execute("SELECT status, COUNT(*) AS n FROM videos GROUP BY status")
        }
        family = GaugeMetricFamily("ctrlf_videos", "Vídeos por status.", labels=["status"])
        for video_status in VideoStatus:
            family.add_metric([video_status.value], float(videos.get(video_status.value, 0)))
        yield family

        rows = conn.execute(
            "SELECT metrics_json FROM jobs WHERE kind='index_video' AND metrics_json IS NOT NULL"
        ).fetchall()
        yield _stage_histogram(rows)

        rt_factor = _last_index_rt_factor(conn)
        rt_family = GaugeMetricFamily(
            "ctrlf_index_rt_factor",
            "Fator de tempo real (tempo de indexação / duração) do último job concluído.",
        )
        if rt_factor is not None:
            rt_family.add_metric([], rt_factor)
        yield rt_family

        usage = conn.execute(
            "SELECT provider, model, SUM(requests) AS req, SUM(errors_429) AS e429"
            " FROM vlm_usage GROUP BY provider, model"
        ).fetchall()
        requests = CounterMetricFamily(
            "ctrlf_vlm_usage_requests",
            "Requisições a providers de VLM (tabela vlm_usage).",
            labels=["provider", "model"],
        )
        errors = CounterMetricFamily(
            "ctrlf_vlm_usage_errors_429",
            "Respostas HTTP 429 de providers de VLM (tabela vlm_usage).",
            labels=["provider", "model"],
        )
        for r in usage:
            requests.add_metric([r["provider"], r["model"]], float(r["req"] or 0))
            errors.add_metric([r["provider"], r["model"]], float(r["e429"] or 0))
        yield requests
        yield errors


class AppMetrics:
    """Registry e instrumentos de uma instância da API."""

    def __init__(self, sqlite_path: Path | str | None) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.search_latency = Histogram(
            "ctrlf_search_latency_seconds",
            "Latência de POST /search (segundos), por modo.",
            labelnames=["mode"],
            buckets=SEARCH_BUCKETS,
            registry=self.registry,
        )
        self.vlm_requests = Counter(
            "ctrlf_vlm_requests_total",
            "Requisições à cadeia VLM na API por provedor e desfecho.",
            labelnames=["provider", "outcome"],
            registry=self.registry,
        )
        if sqlite_path is not None:
            path = Path(sqlite_path)
            self.registry.register(SqliteCollector(lambda: connect(path)))

    def observe_search(self, mode: str, seconds: float) -> None:
        self.search_latency.labels(mode=mode).observe(max(seconds, 0.0))

    def observe_vlm(self, provider: str, outcome: str) -> None:
        self.vlm_requests.labels(provider=provider, outcome=outcome).inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)


def app_metrics(services: Any) -> AppMetrics:
    """Instância única por ``Services`` (logo, por app)."""
    metrics: AppMetrics = services.get("metrics", lambda: AppMetrics(services.settings.sqlite_path))
    return metrics
