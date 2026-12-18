"""``GET /metrics`` (PRD 5.7; nomes do critério da Fase 3): texto Prometheus após busca e job."""

from __future__ import annotations

import re
import shutil

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from ctrlf.api.main import create_app
from ctrlf.api.services import Services
from ctrlf.config import Settings
from ctrlf.observability import app_metrics
from ctrlf.pipeline.stages import Runtime
from ctrlf.queue.client import InlineQueue
from ctrlf.vlm.base import VLMRateLimited, VLMUnavailable
from ctrlf.vlm.chain import VLMChain
from tests.integration.conftest import VIDEO
from tests.integration.retry_env import JobsEnv, jobs_env_fixture  # noqa: F401 - fixture

pytestmark = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe ausente")


def _samples(text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    out = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def test_metrics_expose_search_latency_and_jobs_after_search_and_job(jobs_env: JobsEnv) -> None:
    env = jobs_env
    env.upload()
    env.queue.run_pending()
    failed = env.upload(path=_copy_with_new_hash(env))
    env.fail_at = "visual_embed"
    env.queue.run_pending()
    assert env.job(failed["job_id"])["status"] == "failed"
    visual = env.client.post("/search", json={"query": "vermelho", "mode": "visual"})
    assert visual.status_code == 200
    assert env.client.post("/search", json={"query": "overfitting"}).status_code == 200

    res = env.client.get("/metrics")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/plain")
    text = res.text
    # critério da Fase 3: grep -E "^ctrlf_(search_latency_seconds_bucket|jobs_total)"
    assert len(re.findall(r"^ctrlf_(search_latency_seconds_bucket|jobs_total)", text, re.M)) >= 3
    s = _samples(text)
    assert s[("ctrlf_search_latency_seconds_count", (("mode", "visual"),))] == 1
    assert s[("ctrlf_search_latency_seconds_count", (("mode", "hybrid"),))] == 1
    assert s[("ctrlf_jobs_total", (("status", "succeeded"),))] == 1
    assert s[("ctrlf_jobs_total", (("status", "failed"),))] == 1
    assert s[("ctrlf_jobs_total", (("status", "cancelled"),))] == 0
    assert s[("ctrlf_jobs_active", (("status", "queued"),))] == 0
    assert s[("ctrlf_videos", (("status", "ready"),))] == 1
    assert s[("ctrlf_videos", (("status", "failed"),))] == 1
    # frames rodou nos dois jobs; visual_embed só no que terminou
    assert s[("ctrlf_stage_seconds_count", (("stage", "frames"),))] == 2
    assert s[("ctrlf_stage_seconds_count", (("stage", "visual_embed"),))] == 1
    assert s[("ctrlf_stage_seconds_bucket", (("le", "+Inf"), ("stage", "frames")))] == 2
    assert ("ctrlf_index_rt_factor", ()) in s
    assert s[("ctrlf_index_rt_factor", ())] >= 0.0
    assert "# TYPE ctrlf_jobs_total gauge" in text


def test_metrics_expose_vlm_requests_by_provider_and_outcome(jobs_env: JobsEnv) -> None:
    """PRD 3.4: ``ctrlf_vlm_requests_total{provider,outcome}`` rastreia os desfechos da VLMChain."""

    class _Provider:
        def __init__(
            self, name: str, result: dict[str, object] | Exception, is_cloud: bool = False
        ):
            self.name = name
            self.result = result
            self.is_cloud = is_cloud

        def generate_json(self, prompt, schema, images=(), *, timeout_s=60.0):  # type: ignore[no-untyped-def]
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    env = jobs_env
    uploaded = env.upload()
    env.queue.run_pending()
    vid = uploaded["video_id"]

    # 1) modo padrão (fake): ollama retorna ok (JSON {} que o identify trata como inválido)
    res = env.client.post("/identify", json={"video_id": vid, "t": 1.0, "x": 0.5, "y": 0.5})
    assert res.status_code == 200
    s = _samples(env.client.get("/metrics").text)
    assert s[("ctrlf_vlm_requests_total", (("outcome", "ok"), ("provider", "ollama")))] == 1

    # 2) cadeia customizada exercendo error, rate_limited e skipped

    metrics = app_metrics(env.services)
    settings_cloud = env.settings.model_copy(
        update={"vlm_provider_chain": "ollama,gemini,none", "gemini_api_key": "k"}
    )
    chain = VLMChain(
        settings_cloud,
        {
            "ollama": _Provider("ollama", VLMUnavailable("down")),
            "gemini": _Provider("gemini", VLMRateLimited("429"), is_cloud=True),
        },
        on_outcome=metrics.observe_vlm,
    )
    with pytest.raises(VLMUnavailable):
        chain.run("p", {}, cloud_allowed=True)
    with pytest.raises(VLMUnavailable):
        chain.run("p", {}, cloud_allowed=False)

    s2 = _samples(env.client.get("/metrics").text)
    assert s2[("ctrlf_vlm_requests_total", (("outcome", "error"), ("provider", "ollama")))] == 2
    assert (
        s2[("ctrlf_vlm_requests_total", (("outcome", "rate_limited"), ("provider", "gemini")))] == 1
    )
    assert s2[("ctrlf_vlm_requests_total", (("outcome", "skipped"), ("provider", "gemini")))] == 1


def test_metrics_include_vlm_usage_table(jobs_env: JobsEnv) -> None:
    conn = jobs_env.db()
    try:
        conn.execute(
            "INSERT INTO vlm_usage(day, provider, model, requests, errors_429)"
            " VALUES ('2026-12-13','gemini','m',3,1), ('2026-12-14','gemini','m',2,0)"
        )
        conn.commit()
    finally:
        conn.close()
    s = _samples(jobs_env.client.get("/metrics").text)
    labels = (("model", "m"), ("provider", "gemini"))
    assert s[("ctrlf_vlm_usage_requests_total", labels)] == 5
    assert s[("ctrlf_vlm_usage_errors_429_total", labels)] == 1


def test_each_app_has_its_own_registry(settings: Settings, rt: Runtime) -> None:
    """Duas apps no mesmo processo (testes) não colidem nem compartilham contagens."""
    apps = [
        create_app(settings, services=Services(settings, queue=InlineQueue(), store=rt.store))
        for _ in range(2)
    ]
    with TestClient(apps[0]) as a, TestClient(apps[1]) as b:
        a.post("/search", json={"query": "x", "mode": "visual"})
        sa, sb = _samples(a.get("/metrics").text), _samples(b.get("/metrics").text)
    key = ("ctrlf_search_latency_seconds_count", (("mode", "visual"),))
    assert sa[key] == 1 and key not in sb


def _copy_with_new_hash(env: JobsEnv):  # type: ignore[no-untyped-def]
    """Mesmo vídeo com um byte a mais no fim (outro sha256; o mp4 continua legível)."""
    target = env.settings.data_dir / "other.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(VIDEO.read_bytes() + b"\0")
    return target
