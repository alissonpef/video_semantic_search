"""RF-DETR Nano detector (``rfdetr`` package, Apache-2.0, without ``[plus]`` extra) in PyTorch.

``RFDETRNano(device=...)`` downloads official COCO weights on first run to ``RF_HOME`` (default
``~/.cache/roboflow/models``). ``predict(images_rgb, threshold=conf)`` returns a
``supervision.Detections`` per image with boxes in input-image pixels and class names in
``data["class_name"]``. The COCO checkpoint's ``class_id`` values are sparse 1-indexed COCO
category IDs (1..90: ``1 = person``, ``3 = car``), not indices into an 80-name list;
therefore the name is read from ``class_name``, falling back to ``COCO_CLASSES[class_id]``.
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
    """``cpu`` on cpu profile; ``cuda`` on gpu profiles, falling back to ``cpu`` without CUDA."""
    if profile == "cpu":
        return "cpu"
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        return "cuda"
    log.warning("profile %s has no CUDA available: RF-DETR will run on CPU", profile)
    return "cpu"


def class_names_of(dets: Any) -> list[str]:
    """COCO class name (English) for each box in an RF-DETR ``sv.Detections`` object."""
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

            log.info("loading RF-DETR Nano on %s", self.device)
            self._model = RFDETRNano(device=self.device)
        return self._model

    def detect(self, frames_bgr: Sequence[np.ndarray], conf: float = 0.4) -> list[list[Detection]]:
        if not frames_bgr:
            return []
        model = self._load()
        out: list[list[Detection]] = []
        for start in range(0, len(frames_bgr), self.batch_size):
            # RF-DETR expects RGB; OpenCV decodes as BGR.
            rgb = [
                np.ascontiguousarray(f[..., ::-1])
                for f in frames_bgr[start : start + self.batch_size]
            ]
            preds = model.predict(rgb, threshold=conf, include_source_image=False)
            preds = preds if isinstance(preds, list) else [preds]
            out.extend(to_detections(p) for p in preds)
        return out

    def unload(self) -> None:
        """Release the model (and VRAM on the gpu profile) at the end of the stage (R-06)."""
        self._model = None
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
