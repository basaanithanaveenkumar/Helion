"""Held-out end-to-end behavioral tests for Milestone M5 Google Cloud launcher (Spec §5 M5)."""

import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest

from helion.cli.cloud import main as cloud_main
from helion.cloud.gcp.gcp_config import GcpConfig
from helion.cloud.gcp.gcp_launcher import GcpLauncher
from helion.core.errors.cloud_tool_error import CloudToolError
from helion.core.registry import LAUNCHERS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GCP_YAML = REPO_ROOT / "configs" / "cloud" / "gcp.yaml"


def _write_test_yaml(tmp_path: Path, *, spot: bool = True, delete_on_stop: bool = True) -> Path:
    """Write a standalone valid M5 GCP YAML config rooted inside ``tmp_path``."""
    local_runs = tmp_path / "local_outputs" / "runs"
    yaml_path = tmp_path / "gcp_heldout.yaml"
    lines = [
        "type: gcp",
        "project_id: heldout-gcp-proj",
        "zone: us-central1-a",
        "instance_name: heldout-train-vm",
        "machine_type: g2-standard-12",
        "accelerator_type: nvidia-l4",
        "accelerator_count: 1",
        f"spot: {'true' if spot else 'false'}",
        "boot_disk_size_gb: 200",
        "gcs_bucket: heldout-runs-bkt",
        f"local_output_dir: {local_runs}",
        "train_config: configs/training/smoke.yaml",
        f"delete_on_stop: {'true' if delete_on_stop else 'false'}",
    ]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def test_full_lifecycle_create_train_push_pull_delete_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full ``launch -> stop`` lifecycle runs create -> ssh -> push -> pull -> delete."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    recorded: list[list[str]] = []
    ssh_captured: list[bool] = []

    def _mock_run(cmd: list[str], *_args: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            is_piped = bool(kw.get("capture_output")) or kw.get("stdout") == subprocess.PIPE
            ssh_captured.append(is_piped)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="RUNNING", stderr="")

    monkeypatch.setattr(subprocess, "run", _mock_run)
    config = GcpConfig.from_yaml(_write_test_yaml(tmp_path, spot=True, delete_on_stop=True))
    launcher = LAUNCHERS.build(config.model_dump())
    assert isinstance(launcher, GcpLauncher)

    launcher.launch()
    launcher.stop()

    assert len(recorded) == 5 and ssh_captured[0] is False
    assert recorded[0][:4] == ["gcloud", "compute", "instances", "create"]
    assert "SPOT" in " ".join(recorded[0])
    assert recorded[1][:3] == ["gcloud", "compute", "ssh"]
    assert "configs/training/smoke.yaml" in " ".join(recorded[1])
    assert recorded[2][:3] == ["gcloud", "compute", "ssh"]
    assert config.gcs_run_uri() in " ".join(recorded[2])
    assert recorded[3][:3] == ["gcloud", "storage", "rsync"]
    assert "--recursive" in recorded[3]
    assert recorded[4][:4] == ["gcloud", "compute", "instances", "delete"]
    assert Path(config.local_output_dir).is_dir()


def _make_interrupting_runner(
    sig: signal.Signals, exit_code: int, recorded: list[list[str]], train_captured: list[bool]
) -> Any:
    """Build ``subprocess.run`` stub firing ``sig`` and returning ``exit_code`` on training SSH."""

    def _runner(cmd: list[str], *_a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if not train_captured and cmd[:3] == ["gcloud", "compute", "ssh"]:
            is_piped = bool(kw.get("capture_output")) or kw.get("stdout") == subprocess.PIPE
            train_captured.append(is_piped)
            os.kill(os.getpid(), sig)
            if kw.get("check"):
                raise subprocess.CalledProcessError(exit_code, cmd)
            return subprocess.CompletedProcess(
                args=cmd, returncode=exit_code, stdout=None, stderr=None
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    return _runner


@pytest.mark.parametrize(
    ("sig", "exit_code", "delete_on_stop", "expected_verb"),
    [(signal.SIGINT, 130, False, "stop"), (signal.SIGTERM, 143, True, "delete")],
)
def test_signal_interrupt_mid_training_syncs_before_vm_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sig: signal.Signals,
    exit_code: int,
    delete_on_stop: bool,
    expected_verb: str,
) -> None:
    """Verify SIGINT(130)/SIGTERM(143) mid-training returns interrupted after sync-before-stop."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    recorded: list[list[str]] = []
    train_captured: list[bool] = []
    runner_stub = _make_interrupting_runner(sig, exit_code, recorded, train_captured)
    monkeypatch.setattr(subprocess, "run", runner_stub)

    config = GcpConfig.from_yaml(_write_test_yaml(tmp_path, delete_on_stop=delete_on_stop))
    prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    try:
        result = GcpLauncher(config=config, dry_run=False).launch()
        assert signal.getsignal(signal.SIGINT) == prev_int
        assert signal.getsignal(signal.SIGTERM) == prev_term
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    assert result.get("interrupted") is True and train_captured == [False]
    assert [cmd[:3] for cmd in recorded] == [
        ["gcloud", "compute", "instances"],
        ["gcloud", "compute", "ssh"],
        ["gcloud", "compute", "ssh"],
        ["gcloud", "storage", "rsync"],
        ["gcloud", "compute", "instances"],
    ]
    assert (recorded[0][3], recorded[4][3]) == ("create", expected_verb)


def test_pull_failure_during_stop_preserves_running_vm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify failure during GCS->local pull raises ``CloudToolError`` and preserves the VM."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    recorded: list[list[str]] = []

    def _fail_on_pull(
        cmd: list[str], *_args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        if cmd[:3] == ["gcloud", "storage", "rsync"]:
            if kwargs.get("check"):
                raise subprocess.CalledProcessError(1, cmd, stderr="network drop")
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="drop")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fail_on_pull)
    config = GcpConfig.from_yaml(_write_test_yaml(tmp_path, delete_on_stop=True))
    launcher = GcpLauncher(config=config, dry_run=False)

    with pytest.raises(CloudToolError):
        launcher.stop()

    assert len(recorded) == 2
    assert all(cmd[:4] != ["gcloud", "compute", "instances", "delete"] for cmd in recorded)


def test_cli_cloud_end_to_end_with_mocked_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ``helion-cloud`` CLI executes launch, status, and stop end-to-end."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    recorded: list[list[str]] = []

    def _mock_run(cmd: list[str], *_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="RUNNING", stderr="")

    monkeypatch.setattr(subprocess, "run", _mock_run)
    yaml_path = _write_test_yaml(tmp_path)

    assert cloud_main(["launch", "--config", str(yaml_path)]) == 0
    assert cloud_main(["status", "--config", str(yaml_path)]) == 0
    assert cloud_main(["stop", "--config", str(yaml_path)]) == 0
    assert len(recorded) == 6
    assert cloud_main(["launch", "--config", str(DEFAULT_GCP_YAML), "--dry-run"]) == 0
