"""Unit tests for the helion-race CLI entry point."""

import pytest

from helion.cli.race import main


def test_cli_race_deploy_and_gpus_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    """helion-race gpus and deploy support --dry-run cleanly."""
    assert main(["gpus", "--dry-run"]) == 0
    assert "race gpus" in capsys.readouterr().out

    assert main(["deploy", "--config", "configs/cloud/race.yaml", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "race deploy --gpu 17 --template 1" in out


def test_cli_race_train_and_stop_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    """helion-race train and stop print SSH/SCP/pause commands in --dry-run."""
    rc = main([
        "train", "--config", "configs/cloud/race.yaml",
        "--ssh-host", "45.195.90.155", "--ssh-port", "32768", "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ssh -p 32768 root@45.195.90.155" in out
    assert "helion-train --config configs/training/pretrain/helion_8b_elr_looped.yaml" in out

    rc2 = main([
        "stop", "--config", "configs/cloud/race.yaml", "--pod-id", "pod-99",
        "--ssh-host", "45.195.90.155", "--ssh-port", "32768", "--dry-run",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "scp -r -P 32768" in out2
    assert "race pause pod-99" in out2
