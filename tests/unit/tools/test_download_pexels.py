from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from ctrlf.tools import download_pexels as dp  # type: ignore[union-attr]

PAYLOAD = b"fake-mp4-bytes" * 100
SHA = hashlib.sha256(PAYLOAD).hexdigest()
HEADER = "video_key,source,ref,license,sha256,duration_s\n"


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.host == "api.pexels.com":
        # Regressão: endpoint atual da documentação (/v1); /videos/ sem prefixo será descontinuado.
        assert request.url.path == "/v1/videos/videos/9"
        if request.headers.get("Authorization") != "KEY":
            return httpx.Response(401, json={"code": "Unauthorized"})
        return httpx.Response(
            200,
            json={
                "video_files": [
                    {"file_type": "video/mp4", "height": 1080, "link": "https://cdn.test/hd.mp4"},
                    {"file_type": "video/mp4", "height": 720, "link": "https://cdn.test/720.mp4"},
                    {"file_type": "video/webm", "height": 720, "link": "https://cdn.test/x.webm"},
                ]
            },
        )
    assert str(request.url) == "https://cdn.test/720.mp4"
    return httpx.Response(200, content=PAYLOAD)


def manifest(tmp_path: Path, sha: str) -> Path:
    path = tmp_path / "v.csv"
    path.write_text(HEADER + f"pexels_9,pexels,9,pexels,{sha},10\n", encoding="utf-8")
    return path


def test_pick_file_prefers_720p_mp4() -> None:
    files = [
        {"file_type": "video/mp4", "height": 2160, "link": "a"},
        {"file_type": "video/mp4", "height": 720, "link": "b"},
    ]
    assert dp.pick_file(files)["link"] == "b"
    with pytest.raises(ValueError):
        dp.pick_file([{"file_type": "video/webm", "link": "x"}])


def test_pick_file_skips_hls_and_uses_short_side() -> None:
    """Regressão: a Pexels lista a playlist HLS como video/mp4 com width/height nulos; antes ela
    era escolhida (altura 0 ficava "mais perto" de 720 que um 4K). Vídeo vertical: lado menor."""
    hls = {"quality": "hls", "file_type": "video/mp4", "width": None, "height": None, "link": "h"}
    uhd = {"quality": "uhd", "file_type": "video/mp4", "width": 3840, "height": 2160, "link": "4k"}
    assert dp.pick_file([hls, uhd])["link"] == "4k"
    vertical = [
        {"quality": "hd", "file_type": "video/mp4", "width": 1080, "height": 1920, "link": "1080"},
        {"quality": "hd", "file_type": "video/mp4", "width": 720, "height": 1280, "link": "720"},
    ]
    assert dp.pick_file(vertical)["link"] == "720"
    with pytest.raises(ValueError):
        dp.pick_file([hls])


def test_without_verify_prints_sha_to_fill_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regressão: o README manda rodar sem --verify para obter os hashes; nada era impresso."""
    client = httpx.Client(transport=httpx.MockTransport(handler))
    path = manifest(tmp_path, "")
    rc = dp.run(path, tmp_path / "raw", verify=False, api_key="KEY", client=client)
    assert rc == 0
    assert f"pexels_9 sha256={SHA}" in capsys.readouterr().out


def test_invalid_manifest_is_reported_not_raised(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "v.csv"
    path.write_text(HEADER + "pexels_9,pexels,9,pexels,,-1\n", encoding="utf-8")
    assert dp.run(path, tmp_path / "raw", verify=True, api_key="KEY") == 1
    assert "inválido" in capsys.readouterr().err
    assert dp.run(tmp_path / "missing.csv", tmp_path / "raw", verify=True, api_key="KEY") == 1


def test_download_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    rc = dp.run(
        manifest(tmp_path, SHA), tmp_path / "raw", verify=True, api_key="KEY", client=client
    )
    assert rc == 0
    assert (tmp_path / "raw" / "pexels_9.mp4").read_bytes() == PAYLOAD
    assert "verified 1/1 sha256 OK" in capsys.readouterr().out


def test_sha_mismatch_fails(tmp_path: Path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    rc = dp.run(
        manifest(tmp_path, "0" * 64), tmp_path / "raw", verify=True, api_key="KEY", client=client
    )
    assert rc == 1


def test_missing_key_reports_actionable_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = dp.run(manifest(tmp_path, SHA), tmp_path / "raw", verify=True, api_key=None)
    assert rc == 1
    assert "PEXELS_API_KEY" in capsys.readouterr().err


def test_bad_key_does_not_crash(tmp_path: Path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert (
        dp.run(
            manifest(tmp_path, SHA), tmp_path / "raw", verify=True, api_key="WRONG", client=client
        )
        == 1
    )


def test_rate_limiter_waits_when_window_is_full() -> None:
    slept: list[float] = []
    now = [0.0]
    limiter = dp.RateLimiter(per_hour=2, clock=lambda: now[0], sleep=slept.append)
    limiter.wait()
    now[0] = 10
    limiter.wait()
    now[0] = 20
    limiter.wait()
    assert slept == [pytest.approx(3600 - 20)]


def test_empty_manifest_is_an_error_not_a_vacuous_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "v.csv"
    path.write_text(HEADER, encoding="utf-8")
    assert dp.run(path, tmp_path / "raw", verify=True, api_key="KEY") == 1
    captured = capsys.readouterr()
    assert "verified" not in captured.out
    assert "nenhum vídeo" in captured.err
