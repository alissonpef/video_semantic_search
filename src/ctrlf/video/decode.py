"""Decodificação com OpenCV: frame em ``t``, thumbnails e normalização VFR → CFR (R-13)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

THUMB_WIDTH = 320
THUMB_QUALITY = 80
NORMALIZE_TIMEOUT_S = 3600


class VideoReader:
    """Leitor com seek por milissegundos; reutiliza o ``VideoCapture`` entre leituras."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise AppError(
                ErrorCode.UNSUPPORTED_MEDIA,
                "O OpenCV não conseguiu abrir o vídeo.",
                hint="Reenvie o arquivo; se for VFR, ele será normalizado na ingestão.",
            )
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read_at(self, t_sec: float) -> np.ndarray | None:
        """Frame BGR mais próximo de ``t_sec`` ou ``None`` se não for decodificável."""
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(t_sec, 0.0) * 1000.0)
        ok, frame = self.cap.read()
        return frame if ok else None

    def frames_at(self, timestamps: Iterable[float]) -> Iterator[tuple[float, np.ndarray | None]]:
        for t in timestamps:
            yield t, self.read_at(t)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def resize_to_width(frame: np.ndarray, width: int = THUMB_WIDTH) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    new_h = max(1, round(h * width / w))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def save_thumbnail(frame: np.ndarray, dest: Path, width: int = THUMB_WIDTH) -> None:
    """JPEG de 320 px de largura, qualidade 80 (PRD 5.10)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(
        str(dest), resize_to_width(frame, width), [int(cv2.IMWRITE_JPEG_QUALITY), THUMB_QUALITY]
    )
    if not ok:
        raise OSError(f"não foi possível gravar a thumbnail em {dest}")


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def normalize_to_cfr(src: Path, dst: Path, fps: float) -> None:
    """Reencoda para CFR com GOP curto (seek preciso). Usado só quando o ffprobe indica VFR."""
    if shutil.which("ffmpeg") is None:
        raise AppError(
            ErrorCode.STAGE_FAILED, "ffmpeg não encontrado no PATH.", hint="Instale o ffmpeg."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-c:v", "libx264", "-g", "30", "-r", f"{fps:g}", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-movflags", "+faststart", str(dst),
    ]  # fmt: skip
    proc = subprocess.run(  # noqa: S603 - cmd fixo com ffmpeg verificado acima
        cmd, capture_output=True, text=True, timeout=NORMALIZE_TIMEOUT_S, check=False
    )
    if proc.returncode != 0:
        dst.unlink(missing_ok=True)
        raise AppError(
            ErrorCode.STAGE_FAILED,
            f"Falha ao normalizar o vídeo para CFR: {proc.stderr.strip()[:300]}",
        )
