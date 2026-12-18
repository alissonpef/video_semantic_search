"""Baixa os vídeos Pexels do manifesto do golden set e confere os SHA-256.

Uso: ``PEXELS_API_KEY=... python -m ctrlf.tools.download_pexels
--manifest configs/eval/golden/videos.csv --out data/raw --verify``.
O repositório NÃO redistribui vídeos: só o manifesto com IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from ctrlf.cli_output import write_message
from ctrlf.config import Settings
from ctrlf.eval.golden import VideoEntry, read_videos

# Docs oficiais: endpoints de vídeo em /v1/videos/; os caminhos /videos/ serão descontinuados.
API_VIDEO_URL = "https://api.pexels.com/v1/videos/videos/{id}"
RATE_LIMIT_PER_HOUR = 200  # Pexels: 200 req/h e 20.000 req/mês
SAFETY_MARGIN = 10
CHUNK = 1 << 20
TARGET_HEIGHT = 720

log = logging.getLogger("download_pexels")


class RateLimiter:
    """Janela deslizante de 1 h sobre chamadas à API (downloads do CDN não contam)."""

    def __init__(
        self,
        per_hour: int = RATE_LIMIT_PER_HOUR - SAFETY_MARGIN,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_hour, self.clock, self.sleep = per_hour, clock, sleep
        self.calls: deque[float] = deque()

    def wait(self) -> None:
        now = self.clock()
        hour_s = 3600
        while self.calls and now - self.calls[0] >= hour_s:
            self.calls.popleft()
        if len(self.calls) >= self.per_hour:
            delay = hour_s - (now - self.calls[0])
            log.warning("limite de %d req/h atingido; aguardando %.0f s", self.per_hour, delay)
            self.sleep(max(delay, 0))
        self.calls.append(self.clock())


def _short_side(f: dict[str, Any]) -> int:
    sides = [s for s in (f.get("width"), f.get("height")) if isinstance(s, int) and s > 0]
    return min(sides) if sides else 0


def pick_file(video_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Escolhe o MP4 cujo lado menor está mais próximo de 720 px (vale para vídeos verticais).

    Entradas ``quality == "hls"`` (playlist .m3u8 rotulada como ``video/mp4``, sem dimensões) e
    entradas sem dimensões são descartadas.
    """
    mp4s = [
        f
        for f in video_files
        if f.get("file_type") == "video/mp4"
        and f.get("link")
        and f.get("quality") != "hls"
        and _short_side(f) > 0
    ]
    if not mp4s:
        raise ValueError("resposta da Pexels sem arquivos video/mp4 com dimensões")
    return min(mp4s, key=lambda f: abs(_short_side(f) - TARGET_HEIGHT))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(
    client: httpx.Client, limiter: RateLimiter, entry: VideoEntry, dest: Path, api_key: str
) -> None:
    limiter.wait()
    meta = client.get(
        API_VIDEO_URL.format(id=entry.ref), headers={"Authorization": api_key}, timeout=30
    )
    http_unauthorized = 401
    http_too_many = 429
    if meta.status_code == http_unauthorized:
        raise PermissionError("PEXELS_API_KEY inválida ou ausente (HTTP 401)")
    if meta.status_code == http_too_many:
        raise RuntimeError("Pexels respondeu 429: limite de requisições excedido; tente mais tarde")
    meta.raise_for_status()
    chosen = pick_file(meta.json().get("video_files", []))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with client.stream("GET", chosen["link"], timeout=120, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for block in resp.iter_bytes(CHUNK):
                fh.write(block)
    tmp.replace(dest)


def local_path(entry: VideoEntry, out: Path) -> Path:
    return out / f"{entry.video_key}.mp4" if entry.source == "pexels" else out / entry.ref


def _verify_entry(entry: VideoEntry, dest: Path, *, verify: bool) -> str | None:
    actual = sha256_of(dest)
    if not verify:
        # Sem --verify: informa o hash para preencher a coluna sha256 do manifesto.
        write_message(f"{entry.video_key} sha256={actual}")
        return None
    if not entry.sha256:
        return f"sha256 vazio no manifesto (calculado: {actual})"
    if actual != entry.sha256:
        return f"sha256 difere (manifesto {entry.sha256[:12]}…, arquivo {actual[:12]}…)"
    return None


def _ensure_downloaded(
    entry: VideoEntry,
    dest: Path,
    api_key: str | None,
    limiter: RateLimiter,
    client_box: list[httpx.Client | None],
) -> str | None:
    if dest.exists():
        return None
    if entry.source != "pexels":
        return f"arquivo próprio ausente em {dest}"
    if not api_key:
        return "defina PEXELS_API_KEY para baixar"
    http_client = client_box[0]
    if http_client is None:
        http_client = httpx.Client()
        client_box[0] = http_client
    try:
        download_one(http_client, limiter, entry, dest, api_key)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        return f"falha no download ({exc})"
    return None


def run(
    manifest: Path,
    out: Path,
    *,
    verify: bool,
    api_key: str | None,
    client: httpx.Client | None = None,
) -> int:
    try:
        entries = read_videos(manifest)
    except (OSError, ValueError) as exc:  # ValidationError é subclasse de ValueError
        write_message(f"ERRO: manifesto {manifest} inválido: {exc}", file=sys.stderr)
        return 1
    if not entries:
        write_message(f"ERRO: manifesto {manifest} não tem nenhum vídeo", file=sys.stderr)
        return 1
    limiter = RateLimiter()
    failures: dict[str, str] = {}
    client_box: list[httpx.Client | None] = [client]
    try:
        for entry in entries:
            dest = local_path(entry, out)
            err = _ensure_downloaded(entry, dest, api_key, limiter, client_box)
            if err is None:
                err = _verify_entry(entry, dest, verify=verify)
            if err is not None:
                failures[entry.video_key] = err
    finally:
        if client is None and client_box[0] is not None:
            client_box[0].close()
    ok = len(entries) - len(failures)
    for key, reason in failures.items():
        write_message(f"ERRO: {key}: {reason}", file=sys.stderr)
    if failures:
        write_message(f"falhou: {ok}/{len(entries)} ok")
    elif verify:
        write_message(f"verified {ok}/{len(entries)} sha256 OK")
    else:
        write_message(f"baixados {ok}/{len(entries)} (sem --verify: hashes não conferidos)")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--verify", action="store_true", help="confere o sha256 do manifesto")
    args = parser.parse_args(argv)
    return run(
        args.manifest,
        args.out,
        verify=args.verify,
        api_key=Settings().pexels_api_key.get_secret_value(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
