"""Biblioteca em processo para ablações que exigem reindexar (E4 modelo, E5 amostragem, E6 ΔR@5).

Indexa os vídeos do golden num diretório de trabalho próprio (SQLite + Chroma em disco), com os
mesmos estágios do worker (``pipeline.index_video.execute``) e busca com o ``SearchService`` real.
Nada aqui toca os dados do serviço em execução.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from ctrlf.config import Settings, load_models_config
from ctrlf.eval.golden import GoldenQuery, VideoEntry
from ctrlf.eval.metrics import RankedHit
from ctrlf.schemas.jobs import JobStatus, Stage
from ctrlf.video.sampling import Sampler as Sampler  # noqa: PLC0414

log = logging.getLogger(__name__)
MB = 1024 * 1024
LAB_SEARCH_TIMEOUT_S = 120.0  # modelos reais em CPU: o prazo de 2 s da API não vale aqui


@dataclass(frozen=True)
class LabVideo:
    key: str  # video_key do manifesto (vai no título)
    path: Path


def local_path(entry: VideoEntry, raw_dir: Path) -> Path:
    """Mesma convenção de ``ctrlf.tools.download_pexels`` / ``eval_golden.py``."""
    return raw_dir / f"{entry.video_key}.mp4" if entry.source == "pexels" else raw_dir / entry.ref


def library(videos: Sequence[VideoEntry], raw_dir: Path) -> list[LabVideo]:
    """Vídeos do manifesto em ``raw_dir``; ``FileNotFoundError`` se faltar algum."""
    out: list[LabVideo] = []
    missing: list[LabVideo] = []
    for entry in videos:
        path = local_path(entry, raw_dir)
        (out if path.exists() else missing).append(LabVideo(entry.video_key, path))
    if missing:
        raise FileNotFoundError(", ".join(str(v.path) for v in missing))
    return out


def write_models_yaml(
    dest: Path, profile: str, overrides: Mapping[str, Mapping[str, Any]], base: Path | None = None
) -> Path:
    """Copia ``configs/models.yaml`` (já resolvido) trocando blocos do perfil (ex.: ``visual``)."""
    resolved = load_models_config(base)
    block = dict(resolved[profile])
    for key, values in overrides.items():
        block[key] = {**dict(block.get(key) or {}), **dict(values)}
    resolved[profile] = block
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    return dest


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


@dataclass
class IndexStats:
    n_videos: int
    n_frames: int
    duration_s: float
    index_s: float  # soma dos estágios exceto download
    visual_embed_s: float
    storage_mb: float

    @property
    def ms_per_frame(self) -> float:
        return round(1000.0 * self.visual_embed_s / self.n_frames, 3) if self.n_frames else 0.0

    def as_dict(self) -> dict[str, float]:
        hours = self.duration_s / 3600.0
        return {
            "n_videos": float(self.n_videos),
            "n_frames": float(self.n_frames),
            "duration_s": round(self.duration_s, 3),
            "index_s": round(self.index_s, 3),
            "visual_embed_s": round(self.visual_embed_s, 3),
            "ms_per_frame": self.ms_per_frame,
            "storage_mb": round(self.storage_mb, 3),
            "storage_mb_per_hour": round(self.storage_mb / hours, 1) if hours else 0.0,
        }


class Lab:
    """Uma biblioteca isolada em ``work`` com os ``Settings`` da variante."""

    def __init__(self, settings: Settings, work: Path) -> None:
        import chromadb  # noqa: PLC0415

        from ctrlf.db.sqlite import open_database  # noqa: PLC0415
        from ctrlf.embed import get_image_embedder, get_speech_embedder  # noqa: PLC0415
        from ctrlf.index.chroma_store import ChromaStore  # noqa: PLC0415
        from ctrlf.pipeline.stages import Models, Runtime  # noqa: PLC0415
        from ctrlf.queue.progress import InMemoryBus  # noqa: PLC0415

        self.work = work
        s = settings.model_copy(update={"data_dir": work})
        s.sqlite_path = work / "sqlite" / "ctrlf.db"
        self.settings = s
        self.conn = open_database(s.sqlite_path)
        self._chroma = chromadb.PersistentClient(path=str(work / "chroma"))
        self.store = ChromaStore(
            self._chroma,
            get_image_embedder(s).slug,
            get_speech_embedder(s).slug,
        )
        self.rt = Runtime(s, self.store, Models(s), bus=InMemoryBus())
        self._search: Any = None
        self._id_to_key: dict[str, str] = {}

    @staticmethod
    def _build_task(s: Settings, video_id: str, job_id: str, incoming: Path) -> Any:
        from ctrlf.schemas.tasks import IndexOptions, IndexVideoTask  # noqa: PLC0415
        from ctrlf.schemas.videos import VideoSource  # noqa: PLC0415

        if s.visual_fps is None:
            raise ValueError("Visual sampling rate must be configured")
        return IndexVideoTask(
            job_id=job_id,
            video_id=video_id,
            source=VideoSource.UPLOAD,
            source_ref=str(incoming),
            options=IndexOptions(
                profile=s.profile,
                visual_fps=s.visual_fps,
                asr_engine=s.asr_engine,
                use_youtube_captions=False,
                detect_track=False,
                chapters=False,
            ),
        )

    def index(self, videos: Sequence[LabVideo], sampler: Sampler | None = None) -> IndexStats:
        from ctrlf.db.repo import JobRepo, VideoRepo  # noqa: PLC0415
        from ctrlf.pipeline.index_video import execute  # noqa: PLC0415
        from ctrlf.schemas.primitives import new_job_id, new_video_id  # noqa: PLC0415
        from ctrlf.schemas.videos import VideoSource  # noqa: PLC0415

        s = self.settings
        runtime = replace(self.rt, sampler=sampler) if sampler is not None else self.rt
        n_frames, duration, index_s, visual_s = 0, 0.0, 0.0, 0.0
        for video in videos:
            video_id, job_id = new_video_id(), new_job_id()
            s.incoming_dir.mkdir(parents=True, exist_ok=True)
            incoming = s.incoming_dir / f"{video_id}{video.path.suffix.lower()}"
            shutil.copy2(video.path, incoming)
            VideoRepo(self.conn).create(
                video_id,
                source=VideoSource.UPLOAD,
                sha256=video_id.ljust(64, "0"),
                title=video.key,
            )
            task = self._build_task(s, video_id, job_id, incoming)
            JobRepo(self.conn).create(job_id, video_id, "index_video", task.model_dump_json())
            started = time.perf_counter()
            status = execute(runtime, task, self.conn)
            if status != JobStatus.SUCCEEDED:
                row = JobRepo(self.conn).get_row(job_id)
                detail = f"{row['error_code']}: {row['error_message']}" if row else "?"
                raise RuntimeError(f"indexação de {video.key} terminou {status.value}: {detail}")
            log.info("lab: %s indexado em %.1f s", video.key, time.perf_counter() - started)
            row = JobRepo(self.conn).get_row(job_id)
            stage_s: dict[str, float] = json.loads(row["metrics_json"] or "{}").get(  # type: ignore[index]
                "stage_seconds", {}
            )
            index_s += sum(v for k, v in stage_s.items() if k != Stage.DOWNLOAD.value)
            visual_s += stage_s.get(Stage.VISUAL_EMBED.value, 0.0)
            vrow = VideoRepo(self.conn).get(video_id)
            duration += float(vrow["duration_s"] or 0.0) if vrow else 0.0
            n_frames += VideoRepo(self.conn).counts(video_id)["n_frames"]
            self._id_to_key[video_id] = video.key
        storage = sum(dir_size_bytes(self.work / d) for d in ("thumbs", "chroma", "sqlite"))
        return IndexStats(len(videos), n_frames, duration, index_s, visual_s, storage / MB)

    def searcher(
        self, mode: str, weights: Mapping[str, float] | None = None, top_k: int = 10
    ) -> Callable[[GoldenQuery], list[RankedHit]]:
        from ctrlf.embed import get_speech_embedder, get_visual_text_embedder  # noqa: PLC0415
        from ctrlf.schemas.search import FusionWeights, SearchMode, SearchRequest  # noqa: PLC0415
        from ctrlf.search.service import SearchService  # noqa: PLC0415

        if self._search is None:
            self._search = SearchService(
                self.settings,
                self.store,
                get_visual_text_embedder(self.settings),
                get_speech_embedder(self.settings, device="cpu"),
                modality_timeout_s=LAB_SEARCH_TIMEOUT_S,
            )
        fw = FusionWeights(**weights) if weights is not None else None

        def search(q: GoldenQuery) -> list[RankedHit]:
            req = SearchRequest(query=q.query, mode=SearchMode(mode), top_k=top_k, weights=fw)
            res = self._search.search(req)
            return [
                RankedHit(self._id_to_key.get(h.video_id, h.video_id), h.t_best) for h in res.hits
            ]

        return search

    def close(self) -> None:
        from ctrlf.index.chroma_store import close_client  # noqa: PLC0415

        self.conn.close()
        pool = getattr(self._search, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
        # libera os arquivos do Chroma (no Windows, senão vaza FDs e bloqueia rmtree)
        close_client(self._chroma)
