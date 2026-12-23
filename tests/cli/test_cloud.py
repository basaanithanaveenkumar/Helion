"""Unit tests for ``helion-cloud`` CLI and ``helion-run`` cloud dispatch (Spec §4 & §5 M5)."""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from helion.cli.cloud import main
from helion.cli.run import main as run_main

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GCP_YAML = REPO_ROOT / "configs" / "cloud" / "gcp.yaml"


@pytest.mark.parametrize(
    ("subcommand", "expected_snippets"),
    [
        ("launch", ("gcloud", "instances create", "compute ssh")),
        ("status", ("gcloud", "instances describe")),
        ("sync", ("gcloud", "storage rsync")),
        ("stop", ("gcloud", "storage rsync", "instances delete")),
    ],
)
def test_helion_cloud_subcommands_dry_run_print_gcloud_commands(
    subcommand: str,
    expected_snippets: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Verify ``helion-cloud <subcmd> --config ... --dry-run`` exits 0 and logs ``gcloud`` cmds."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: None)

    exit_code = main([subcommand, "--config", str(DEFAULT_GCP_YAML), "--dry-run"])
    captured = capfd.readouterr()
    combined_output = f"{captured.out}\n{captured.err}"

    assert exit_code == 0
    for snippet in expected_snippets:
        assert snippet in combined_output


def test_helion_cloud_status_non_dry_run_prints_instance_status(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Verify non-dry-run ``helion-cloud status`` outputs the queried GCE instance status text."""
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")

    def _describe_run(cmd: list[str], *_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="PROVISIONING\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _describe_run)

    exit_code = main(["status", "--config", str(DEFAULT_GCP_YAML)])
    captured = capfd.readouterr()
    assert exit_code == 0
    assert "PROVISIONING" in f"{captured.out}\n{captured.err}"


def test_helion_run_dispatches_gcp_cloud_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``helion-run --config <gcp.yaml>`` dispatches cloud configs to ``cli.cloud``."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    recorded: list[list[str]] = []

    def _ok_run(cmd: list[str], *_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_run)

    exit_code = run_main(["--config", str(DEFAULT_GCP_YAML)])
    assert exit_code == 0
    assert len(recorded) >= 2
    assert recorded[0][:4] == ["gcloud", "compute", "instances", "create"]
    assert recorded[1][:3] == ["gcloud", "compute", "ssh"]


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["invalid-subcommand", "--config", str(DEFAULT_GCP_YAML), "--dry-run"],
        ["launch", "--dry-run"],
        [],
    ],
    ids=["unknown_subcommand", "missing_config_flag", "no_arguments"],
)
def test_helion_cloud_invalid_arguments_fail_cleanly(bad_argv: list[str]) -> None:
    """Verify invalid subcommands or missing ``--config`` exit with non-zero status."""
    try:
        return_code = main(bad_argv)
    except SystemExit as exc:
        assert exc.code not in (0, None)
    else:
        assert return_code != 0
