"""Arquivos de um vídeo no disco: original, legendas, temporários, miniaturas e recortes."""

from __future__ import annotations

import shutil

from ctrlf.config import Settings


def remove_video_files(settings: Settings, video_id: str) -> None:
    """Remove tudo o que pertence a ``video_id`` em ``data/``.

    Cobre o arquivo final e o que fica ao lado dele (legendas ``.vtt`` e ``.part`` do yt-dlp,
    temporário ``.cfr.mp4`` da normalização VFR), o upload ainda em ``incoming/``, miniaturas e
    recortes. Os IDs têm tamanho fixo, então ``{video_id}.*`` não alcança outro vídeo.
    """
    for directory in (settings.videos_dir, settings.incoming_dir):
        for path in directory.glob(f"{video_id}.*"):
            path.unlink(missing_ok=True)
    shutil.rmtree(settings.thumbs_dir / video_id, ignore_errors=True)
    shutil.rmtree(settings.crops_dir / video_id, ignore_errors=True)
