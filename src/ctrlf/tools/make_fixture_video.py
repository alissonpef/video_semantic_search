"""Gera ``sample_3scenes.mp4`` (seção 6.8): 12 s, 10 fps, 320x240, sem áudio.

0-4 s fundo vermelho + círculo branco; 4-8 s azul + quadrado; 8-12 s verde + triângulo.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ctrlf.cli_output import write_message

WIDTH, HEIGHT, FPS = 320, 240, 10
SCENE_SECONDS = 4
# Cores em BGR para o OpenCV
SCENES = (
    ((0, 0, 220), "circle"),  # vermelho
    ((220, 0, 0), "square"),  # azul
    ((0, 180, 0), "triangle"),  # verde
)
WHITE = (255, 255, 255)


def render_frame(background: tuple[int, int, int], shape: str) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), background, dtype=np.uint8)
    cx, cy = WIDTH // 2, HEIGHT // 2
    if shape == "circle":
        cv2.circle(frame, (cx, cy), 50, WHITE, -1)
    elif shape == "square":
        cv2.rectangle(frame, (cx - 50, cy - 50), (cx + 50, cy + 50), WHITE, -1)
    else:
        points = np.array([[cx, cy - 55], [cx - 55, cy + 45], [cx + 55, cy + 45]], dtype=np.int32)
        cv2.fillPoly(frame, [points], WHITE)
    return frame


def to_h264(path: Path) -> bool:
    """Regrava em H.264/yuv420p (tocável em navegadores). OpenCV só escreve MPEG-4 parte 2."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    tmp = path.with_suffix(".h264.mp4")
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp),
    ]
    if subprocess.run(cmd, check=False).returncode != 0:  # noqa: S603
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(path)
    return True


def make_fixture(out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV não conseguiu abrir o gravador de vídeo para {out}")
    try:
        for background, shape in SCENES:
            frame = render_frame(background, shape)
            for _ in range(SCENE_SECONDS * FPS):
                writer.write(frame)
    finally:
        writer.release()
    to_h264(out)  # best-effort: sem ffmpeg a fixture continua válida para os testes
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/sample_3scenes.mp4"))
    args = parser.parse_args(argv)
    path = make_fixture(args.out)
    write_message(f"fixture gerada: {path} ({path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
