"""Detector RF-DETR Nano (pacote ``rfdetr``, Apache-2.0, sem o extra ``[plus]``) em PyTorch.

``RFDETRNano(device=...)`` baixa os pesos COCO oficiais na 1ª execução para ``RF_HOME`` (padrão
``~/.cache/roboflow/models``). ``predict(images_rgb, threshold=conf)`` devolve um
``supervision.Detections`` por imagem, com caixas em pixels da imagem de entrada e o nome da classe
em ``data["class_name"]``. Os ``class_id`` do checkpoint COCO são os ids de categoria COCO
(1-indexados e esparsos, 1..90: ``1 = person``, ``3 = car``), não posições na lista de 80 nomes;
por isso o nome vem de ``class_name`` e, na falta dele, de ``COCO_CLASSES[class_id]``.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from ctrlf.config import Settings
from ctrlf.detect.base import Detection

log = logging.getLogger(__name__)

BATCH_SIZE = 8


def resolve_device(profile: str) -> str:
    """``cpu`` no perfil cpu; ``cuda`` nos perfis gpu, caindo para ``cpu`` se não houver CUDA."""
    if profile == "cpu":
        return "cpu"
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        return "cuda"
    log.warning("perfil %s sem CUDA disponível: RF-DETR vai rodar em CPU", profile)
    return "cpu"


def class_names_of(dets: Any) -> list[str]:
    """Nome COCO (inglês) de cada caixa de um ``sv.Detections`` do RF-DETR."""
    names = dets.data.get("class_name") if dets.data else None
    if names is not None and len(names) == len(dets):
        return [str(n) for n in names]
    from rfdetr.assets.coco_classes import COCO_CLASSES  # noqa: PLC0415

    ids = dets.class_id if dets.class_id is not None else np.full(len(dets), -1)
    return [COCO_CLASSES.get(int(i), f"class_{int(i)}") for i in ids]


def to_detections(dets: Any) -> list[Detection]:
    if len(dets) == 0:
        return []
    names = class_names_of(dets)
    confs = dets.confidence if dets.confidence is not None else np.ones(len(dets))
    return [
        Detection(float(x1), float(y1), float(x2), float(y2), name, float(conf))
        for (x1, y1, x2, y2), name, conf in zip(dets.xyxy, names, confs, strict=True)
    ]


class RFDETRDetector:
    name = "rfdetr-nano"

    def __init__(
        self, settings: Settings, device: str | None = None, batch_size: int = BATCH_SIZE
    ) -> None:
        self.settings = settings
        self._device = device
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = resolve_device(self.settings.profile)
        return self._device

    def _load(self) -> Any:
        if self._model is None:
            from rfdetr import RFDETRNano  # noqa: PLC0415

            log.info("carregando RF-DETR Nano em %s", self.device)
            self._model = RFDETRNano(device=self.device)
        return self._model

    def detect(self, frames_bgr: Sequence[np.ndarray], conf: float = 0.4) -> list[list[Detection]]:
        if not frames_bgr:
            return []
        model = self._load()
        out: list[list[Detection]] = []
        for start in range(0, len(frames_bgr), self.batch_size):
            # O RF-DETR espera RGB; o OpenCV decodifica em BGR.
            rgb = [
                np.ascontiguousarray(f[..., ::-1])
                for f in frames_bgr[start : start + self.batch_size]
            ]
            preds = model.predict(rgb, threshold=conf, include_source_image=False)
            preds = preds if isinstance(preds, list) else [preds]
            out.extend(to_detections(p) for p in preds)
        return out

    def unload(self) -> None:
        """Libera o modelo (e a VRAM no perfil gpu) ao fim do estágio (R-06)."""
        self._model = None
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
