"""Per-video files on disk: original, subtitles, temporaries, thumbnails, and crops."""

from __future__ import annotations

import shutil

from ctrlf.config import Settings


def remove_video_files(settings: Settings, video_id: str) -> None:
    """Remove everything belonging to ``video_id`` under ``data/``.

    Covers the final file and its sidecars (``.vtt`` subtitles, yt-dlp ``.part`` files,
    ``.cfr.mp4`` temporary from VFR normalization), any upload still in ``incoming/``,
    thumbnails, and crops. IDs have a fixed length, so ``{video_id}.*`` never matches another
    video.
    """
    for directory in (settings.videos_dir, settings.incoming_dir):
        for path in directory.glob(f"{video_id}.*"):
            path.unlink(missing_ok=True)
    shutil.rmtree(settings.thumbs_dir / video_id, ignore_errors=True)
    shutil.rmtree(settings.crops_dir / video_id, ignore_errors=True)
