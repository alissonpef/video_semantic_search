"""Exercise the installed command groups through their public dispatcher."""

from __future__ import annotations

import pytest

from ctrlf.cli import main


@pytest.mark.parametrize(
    ("command", "option"),
    [
        (["bench", "identify"], "--video-id"),
        (["bench", "index"], "--profile"),
        (["bench", "search"], "--api"),
        (["contract", "make-fixture"], "--out"),
        (["contract", "snapshot"], "--help"),
        (["data", "download-pexels"], "--manifest"),
        (["dev"], "--mlops"),
        (["eval", "chapters"], "--gt"),
        (["eval", "experiment", "e5"], "--work-dir"),
        (["eval", "golden"], "--golden"),
        (["eval", "identify"], "--provider"),
        (["eval", "qvh"], "--ids"),
        (["jobs", "wait"], "--timeout"),
        (["models", "export"], "--model"),
        (["models", "pin"], "--check"),
        (["train", "siglip"], "--revision"),
        (["train", "export-siglip"], "--run"),
        (["train", "rfdetr"], "--dataset"),
    ],
)
def test_subcommand_help(
    command: list[str], option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([*command, "--help"])
    assert exit_info.value.code == 0
    assert option in capsys.readouterr().out


def test_root_and_group_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "train" in capsys.readouterr().out
    assert main(["models"]) == 0
    assert "export" in capsys.readouterr().out


def test_siglip_smoke_does_not_require_training_data(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["train", "siglip", "--smoke"]) == 0
    assert "LoRA" in capsys.readouterr().out
