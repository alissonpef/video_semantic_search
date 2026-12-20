"""Identificação de objeto por clique (PRD 5.13, RF-23/RF-24).

frame exato → detector (menor caixa que contém o clique, ou janela de 25%) → ``person`` encerra
("pessoa", sem VLM e sem links) → recorte com 10% de margem → zero-shot SigLIP 2 → validação
top-K por VLM (opcional) → confiança heurística (+ calibração isotônica, se houver) → links de
busca → persistência em ``identifications``.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from ctrlf.config import Settings
from ctrlf.db.repo import VideoRepo
from ctrlf.db.repo_identify import IdentificationRepo
from ctrlf.detect.base import Detection, Detector
from ctrlf.errors import AppError
from ctrlf.schemas.identify import (
    BBox,
    Candidate,
    IdentifyRequest,
    IdentifyResponse,
    SearchLink,
    VLMVerdict,
)
from ctrlf.schemas.primitives import ErrorCode
from ctrlf.schemas.videos import VideoStatus
from ctrlf.video.decode import VideoReader, bgr_to_rgb
from ctrlf.vlm.base import VLMError
from ctrlf.vlm.calibration import IsotonicCalibrator, load_calibrator
from ctrlf.vlm.chain import VLMChain
from ctrlf.vlm.prompts import IDENTIFY_SCHEMA, OTHER_PREFIX, identify_prompt
from ctrlf.vlm.zeroshot import ZeroShotClassifier, load_vocabulary, normalize_label

log = logging.getLogger(__name__)

PERSON_CLASS = "person"
PERSON_LABEL_PT = "pessoa"
FALLBACK_FRACTION = 0.25
CROP_MARGIN = 0.10
CROP_QUALITY = 90
VLM_TIMEOUT_S = 60.0
LEVEL_HIGH, LEVEL_MEDIUM = 0.70, 0.40
OUT_OF_VOCAB_WARNING = "rótulo fora do vocabulário; confiança reduzida"
NO_VLM_WARNING = "vlm: nenhum provedor respondeu; resultado só do zero-shot"

Box = tuple[float, float, float, float]  # pixels (x1, y1, x2, y2)


# ------------------------------------------------------------------ funções puras
def new_identification_id() -> str:
    return f"idf_{uuid.uuid4().hex[:12]}"


def confidence_level(confidence: float) -> str:
    if confidence >= LEVEL_HIGH:
        return "alta"
    if confidence >= LEVEL_MEDIUM:
        return "media"
    return "baixa"


def select_box(detections: Sequence[Detection], px: float, py: float) -> Detection | None:
    """Caixa de **menor área** que contém o ponto ``(px, py)`` (pixels)."""
    inside = [d for d in detections if d.contains(px, py)]
    return min(inside, key=lambda d: d.area) if inside else None


def fallback_window(width: int, height: int, px: float, py: float) -> Box:
    """Quadrado de lado = 25% do lado menor, centrado no clique e deslocado para caber no quadro."""
    side = FALLBACK_FRACTION * min(width, height)
    x1 = min(max(px - side / 2, 0.0), width - side)
    y1 = min(max(py - side / 2, 0.0), height - side)
    return (x1, y1, x1 + side, y1 + side)


def crop_with_margin(frame: np.ndarray, box: Box, margin: float = CROP_MARGIN) -> np.ndarray:
    """Recorte com ``margin`` da largura/altura da caixa em cada lado, limitado ao quadro."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = max(0, int(np.floor(x1 - mx))), max(0, int(np.floor(y1 - my)))
    right, bottom = min(w, int(np.ceil(x2 + mx))), min(h, int(np.ceil(y2 + my)))
    right, bottom = max(right, left + 1), max(bottom, top + 1)
    return frame[top:bottom, left:right]


def normalized_box(box: Box, width: int, height: int) -> BBox:
    def clamp(v: float) -> float:
        return min(1.0, max(0.0, v))

    x1, y1, x2, y2 = box
    return BBox(
        x1=clamp(x1 / width), y1=clamp(y1 / height), x2=clamp(x2 / width), y2=clamp(y2 / height)
    )


def search_links(label_pt: str) -> list[SearchLink]:
    """URLs de busca (nenhuma requisição é feita pelo servidor)."""
    q = quote_plus(label_pt)
    return [
        SearchLink(engine="google", url=f"https://www.google.com/search?q={q}"),
        SearchLink(engine="bing", url=f"https://www.bing.com/search?q={q}"),
        SearchLink(engine="duckduckgo", url=f"https://duckduckgo.com/?q={q}"),
    ]


class RawVerdict(BaseModel):
    """JSON devolvido pelo VLM (validação tolerante: recorta valores fora da faixa)."""

    label_pt: str
    picked_from_candidates: bool
    self_confidence: float
    rationale: str = ""


def parse_verdict(data: dict[str, Any]) -> RawVerdict:
    raw = RawVerdict.model_validate(data)
    label = raw.label_pt.strip()
    if normalize_label(label).startswith(normalize_label(OTHER_PREFIX)):
        label = label.split(":", 1)[1].strip()
        raw.picked_from_candidates = False
    if not label:
        raise ValueError("label_pt vazio")
    raw.label_pt = label
    raw.self_confidence = min(1.0, max(0.0, float(raw.self_confidence)))
    raw.rationale = raw.rationale.strip()[:200]
    return raw


def match_candidate(label: str, candidates: Sequence[Candidate]) -> int | None:
    """Índice do candidato com o mesmo rótulo (PT ou EN, sem acentos/caixa)."""
    key = normalize_label(label)
    for i, cand in enumerate(candidates):
        if key in (normalize_label(cand.label_pt), normalize_label(cand.label_en)):
            return i
    return None


@dataclass(frozen=True)
class Decision:
    final_label_pt: str
    confidence: float
    matched: bool
    warnings: tuple[str, ...] = ()


def decide(candidates: Sequence[Candidate], verdict: RawVerdict | None) -> Decision:
    """Confiança final heurística (PRD 5.13, passo 7)."""
    top1 = candidates[0]
    if verdict is None:
        return Decision(top1.label_pt, top1.prob, matched=False)
    s = verdict.self_confidence
    j = match_candidate(verdict.label_pt, candidates)
    if j == 0:
        return Decision(top1.label_pt, 0.6 * top1.prob + 0.4 * s, matched=True)
    if j is not None:
        cand = candidates[j]
        return Decision(cand.label_pt, 0.6 * cand.prob + 0.4 * s * 0.8, matched=True)
    return Decision(
        verdict.label_pt, 0.4 * s * 0.5, matched=False, warnings=(OUT_OF_VOCAB_WARNING,)
    )


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


# ------------------------------------------------------------------ serviço
class IdentifyService:
    def __init__(
        self,
        settings: Settings,
        *,
        detector: Detector,
        zeroshot: ZeroShotClassifier,
        chain: VLMChain | None,
        calibrator: IsotonicCalibrator | None = None,
    ) -> None:
        self.settings = settings
        self.detector = detector
        self.zeroshot = zeroshot
        self.chain = chain
        self.calibrator = calibrator

    # -- validação de entrada
    def _video(self, conn: sqlite3.Connection, req: IdentifyRequest) -> sqlite3.Row:
        row = VideoRepo(conn).get(req.video_id)
        if row is None:
            raise AppError(ErrorCode.VIDEO_NOT_FOUND, "Vídeo não encontrado.")
        if req.provider == "gemini" and not row["cloud_vlm_allowed"]:
            raise AppError(
                ErrorCode.CLOUD_NOT_ALLOWED,
                "Este vídeo não autorizou o envio de quadros para a nuvem.",
                hint='Use provider "ollama"/"none" ou reenvie o vídeo com cloud_vlm_allowed=true.',
            )
        path = Path(row["file_path"]) if row["file_path"] else None
        if row["status"] != VideoStatus.READY.value or path is None or not path.is_file():
            raise AppError(
                ErrorCode.VIDEO_NOT_READY,
                "O vídeo ainda não terminou de ser indexado.",
                hint="Aguarde o job de indexação (GET /jobs/{id}).",
            )
        return row

    def _frame(self, row: sqlite3.Row, t: float) -> np.ndarray:
        duration = row["duration_s"]
        if duration:
            t = min(t, max(0.0, float(duration) - 0.05))
        with VideoReader(row["file_path"]) as reader:
            frame = reader.read_at(t)
            if frame is None and t > 0:
                frame = reader.read_at(max(0.0, t - 0.5))
        if frame is None:
            raise AppError(
                ErrorCode.STAGE_FAILED,
                f"Não foi possível decodificar o quadro em t={t:.2f} s.",
                hint="Escolha um instante dentro da duração do vídeo.",
                status_code=422,
            )
        return frame

    def _save_crop(self, video_id: str, ident_id: str, crop: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), CROP_QUALITY])
        if not ok:
            raise OSError("falha ao codificar o recorte em JPEG")
        data = buf.tobytes()
        dest = crop_path(self.settings, video_id, ident_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return data

    # -- VLM
    def _ask_vlm(
        self,
        req: IdentifyRequest,
        candidates: Sequence[Candidate],
        crop_jpeg: bytes,
        cloud_allowed: bool,
        warnings: list[str],
    ) -> tuple[RawVerdict, str, str] | None:
        if req.provider == "none" or self.chain is None:
            return None
        providers = None if req.provider == "auto" else [req.provider]
        prompt = identify_prompt([c.label_pt for c in candidates])
        try:
            result = self.chain.run(
                prompt,
                IDENTIFY_SCHEMA,
                [crop_jpeg],
                cloud_allowed=cloud_allowed,
                providers=providers,
                timeout_s=VLM_TIMEOUT_S,
            )
        except VLMError as exc:
            warnings.extend(getattr(exc, "warnings", None) or [str(exc)])
            warnings.append(NO_VLM_WARNING)
            return None
        warnings.extend(result.warnings)
        if result.provider not in ("ollama", "gemini"):
            warnings.append(f"{result.provider}: provedor não suportado no veredito")
            return None
        try:
            return parse_verdict(result.data), result.provider, result.model or result.provider
        except (ValidationError, ValueError) as exc:
            log.warning("veredito do VLM inválido: %s", exc)
            warnings.append(
                f"{result.provider}: resposta fora do schema; resultado só do zero-shot"
            )
            return None

    # -- fluxo principal
    def identify(self, conn: sqlite3.Connection, req: IdentifyRequest) -> IdentifyResponse:
        t0 = time.perf_counter()
        row = self._video(conn, req)
        frame = self._frame(row, req.t)
        h, w = frame.shape[:2]
        px, py = req.x * w, req.y * h
        detections = self.detector.detect([frame], self.settings.detect_conf)[0]
        det = select_box(detections, px, py)
        box: Box = (det.x1, det.y1, det.x2, det.y2) if det else fallback_window(w, h, px, py)
        ident_id = new_identification_id()
        crop = crop_with_margin(frame, box)
        crop_jpeg = self._save_crop(req.video_id, ident_id, crop)
        common: dict[str, Any] = {
            "id": ident_id,
            "box": normalized_box(box, w, h),
            "box_source": "detector" if det else "fallback_window",
            "detector_class": det.cls if det else None,
            "detector_conf": _clip01(det.conf) if det else None,
            "crop_url": f"/crops/{ident_id}.jpg",
        }
        if det is not None and det.cls == PERSON_CLASS:
            response = self._person_response(common, det, t0)
        else:
            response = self._object_response(common, req, crop, crop_jpeg, row, t0)
        IdentificationRepo(conn).insert(
            ident_id,
            video_id=req.video_id,
            t_sec=req.t,
            x=req.x,
            y=req.y,
            result_json=response.model_dump_json(),
            provider=response.vlm.provider if response.vlm else "none",
            latency_ms=response.latency_ms,
        )
        return response

    def _person_response(
        self, common: dict[str, Any], det: Detection, t0: float
    ) -> IdentifyResponse:
        """RF-24: "pessoa", confiança do detector, sem VLM, sem links e sem identidade."""
        conf = _clip01(det.conf)
        return IdentifyResponse(
            **common,
            candidates=[Candidate(label_pt=PERSON_LABEL_PT, label_en=PERSON_CLASS, prob=conf)],
            vlm=None,
            final_label_pt=PERSON_LABEL_PT,
            confidence=conf,
            confidence_level=confidence_level(conf),  # type: ignore[arg-type]
            calibrated=False,
            search_links=[],
            warnings=[],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _object_response(  # noqa: PLR0913, PLR0917
        self,
        common: dict[str, Any],
        req: IdentifyRequest,
        crop: np.ndarray,
        crop_jpeg: bytes,
        row: sqlite3.Row,
        t0: float,
    ) -> IdentifyResponse:
        warnings: list[str] = []
        candidates = self.zeroshot.classify(bgr_to_rgb(crop), req.top_k)
        asked = self._ask_vlm(req, candidates, crop_jpeg, bool(row["cloud_vlm_allowed"]), warnings)
        raw = asked[0] if asked else None
        decision = decide(candidates, raw)
        warnings.extend(decision.warnings)
        vlm = None
        if asked:
            raw, provider, model = asked
            vlm = VLMVerdict(
                provider=provider,  # type: ignore[arg-type]
                model=model,
                label_pt=raw.label_pt,
                picked_from_candidates=decision.matched,
                self_confidence=raw.self_confidence,
                rationale=raw.rationale,
            )
        confidence = _clip01(decision.confidence)
        if self.calibrator is not None:
            confidence = self.calibrator(confidence)
        return IdentifyResponse(
            **common,
            candidates=candidates,
            vlm=vlm,
            final_label_pt=decision.final_label_pt,
            confidence=confidence,
            confidence_level=confidence_level(confidence),  # type: ignore[arg-type]
            calibrated=self.calibrator is not None,
            search_links=search_links(decision.final_label_pt),
            warnings=warnings,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def crop_path(settings: Settings, video_id: str, ident_id: str) -> Path:
    """``data/crops/{video_id}/{id}.jpg`` (a pasta por vídeo é removida no DELETE do vídeo)."""
    return settings.crops_dir / video_id / f"{ident_id}.jpg"


def vocab_dir(settings: Settings) -> Path:
    return Path(settings.models_yaml).parent / "vocab"


def build_identify_service(
    settings: Settings,
    *,
    detector: Detector | None = None,
    chain: VLMChain | None = None,
) -> IdentifyService:
    """Monta o serviço com os modelos da API (CPU). Calibração só fora do modo fake."""
    from ctrlf.detect import get_detector  # noqa: PLC0415
    from ctrlf.embed import get_image_embedder, get_visual_text_embedder  # noqa: PLC0415
    from ctrlf.vlm import get_vlm_chain  # noqa: PLC0415

    text = get_visual_text_embedder(settings)
    image: Any = (
        text if hasattr(text, "embed_images") else get_image_embedder(settings, device="cpu")
    )
    zeroshot = ZeroShotClassifier(
        load_vocabulary(vocab_dir(settings)),
        text,
        image,
        settings.data_dir / "cache" / "vocab_text",
    )
    return IdentifyService(
        settings,
        detector=detector or get_detector(settings),
        zeroshot=zeroshot,
        chain=chain or get_vlm_chain(settings),
        calibrator=None if settings.fake_models else load_calibrator(),
    )
