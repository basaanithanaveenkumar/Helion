"""Unit tests for ``GcpLauncher`` GCE flags, sync-before-stop, and SIGINT trap (Spec §5 M5)."""

import os
import shlex
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest

from helion.cloud.gcp.gcloud_runner import GcloudRunner
from helion.cloud.gcp.gcp_config import GcpConfig
from helion.cloud.gcp.gcp_launcher import GcpLauncher
from helion.core.errors.cloud_tool_error import CloudToolError
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAUNCHERS


def _make_config(
    tmp_path: Path, *, spot: bool = True, delete_on_stop: bool = True,
    max_hours: float | None = None,
) -> GcpConfig:
    """Construct a test ``GcpConfig`` isolated under ``tmp_path``."""
    return GcpConfig(
        project_id="helion-unit-proj",
        instance_name="helion-unit-vm",
        gcs_bucket="helion-unit-bucket",
        local_output_dir=str(tmp_path / "runs"),
        spot=spot,
        delete_on_stop=delete_on_stop,
        max_run_hours=max_hours,
    )


def _flag_value(command: list[str], flag: str) -> str | None:
    """Extract value for ``--flag=value`` or ``['--flag', 'value']`` from ``command``."""
    prefix = f"{flag}="
    for idx, token in enumerate(command):
        if token.startswith(prefix):
            return token[len(prefix) :]
        if token == flag and idx + 1 < len(command):
            return command[idx + 1]
    return None


def _sentinel_sigint(_signum: int, _frame: Any) -> None:
    """No-op SIGINT handler verifying previous handler restoration."""


def _sentinel_sigterm(_signum: int, _frame: Any) -> None:
    """No-op SIGTERM handler verifying previous handler restoration."""


def test_registry_build_and_constructor_validation(tmp_path: Path) -> None:
    """Verify ``LAUNCHERS.build`` and ``GcpLauncher`` argument validation (Spec §5 M5)."""
    assert "gcp" in LAUNCHERS and LAUNCHERS.get("gcp") is GcpLauncher
    launcher = LAUNCHERS.build(
        {"type": "gcp", "project_id": "reg-proj", "gcs_bucket": "reg-bkt", "dry_run": True}
    )
    assert isinstance(launcher, GcpLauncher) and launcher.runner.dry_run is True

    with pytest.raises(ConfigSchemaError):
        LAUNCHERS.build({"type": "gcp"})
    cfg = _make_config(tmp_path)
    with pytest.raises(ValueError):
        GcpLauncher(config=cfg, project_id="conflicting-proj")
    with pytest.raises(ValueError):
        GcpLauncher(config=cfg, runner=GcloudRunner(dry_run=False), dry_run=True)


def test_build_create_command_spot_ondemand_and_max_run_hours(tmp_path: Path) -> None:
    """Verify ``build_create_command`` toggles ``SPOT``, ``--max-run-duration``, and GCE flags."""
    spot_cfg = _make_config(tmp_path, spot=True, max_hours=1.5)
    spot_cmd = GcpLauncher(config=spot_cfg, dry_run=True).build_create_command()

    assert spot_cmd[:4] == ["gcloud", "compute", "instances", "create"]
    assert "helion-unit-vm" in spot_cmd
    assert _flag_value(spot_cmd, "--provisioning-model") == "SPOT"
    assert _flag_value(spot_cmd, "--max-run-duration") == "5400s"
    assert _flag_value(spot_cmd, "--project") == "helion-unit-proj"
    assert _flag_value(spot_cmd, "--zone") == "us-central1-a"
    assert _flag_value(spot_cmd, "--machine-type") == "g2-standard-12"
    accel_val = _flag_value(spot_cmd, "--accelerator") or ""
    assert "nvidia-l4" in accel_val and "1" in accel_val
    assert _flag_value(spot_cmd, "--image-family") == spot_cfg.image_family
    assert _flag_value(spot_cmd, "--image-project") == spot_cfg.image_project
    assert "200" in (_flag_value(spot_cmd, "--boot-disk-size") or "")

    ondemand_cmd = GcpLauncher(
        config=_make_config(tmp_path, spot=False, max_hours=None), dry_run=True
    ).build_create_command()
    assert _flag_value(ondemand_cmd, "--provisioning-model") is None
    assert _flag_value(ondemand_cmd, "--max-run-duration") is None
    assert "SPOT" not in " ".join(ondemand_cmd)


def test_build_train_ssh_command_quotes_paths_with_spaces(tmp_path: Path) -> None:
    """Verify ``build_train_ssh_command`` shell-quotes ``remote_repo_dir`` and ``train_config``."""
    spaced_cfg = GcpConfig(
        project_id="helion-unit-proj",
        gcs_bucket="helion-unit-bucket",
        local_output_dir=str(tmp_path / "runs"),
        remote_repo_dir="/opt/helion workspace",
        train_config="configs/smoke dir/train 1.yaml",
    )
    ssh_cmd = GcpLauncher(config=spaced_cfg, dry_run=True).build_train_ssh_command()
    joined = " ".join(ssh_cmd)
    assert shlex.quote("/opt/helion workspace") in joined
    assert shlex.quote("configs/smoke dir/train 1.yaml") in joined


def test_dry_run_launch_status_and_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``launch()``, ``status()``, and ``sync()`` succeed in dry-run without ``gcloud``."""
    monkeypatch.setattr(shutil, "which", lambda _binary: None)
    launcher = GcpLauncher(config=_make_config(tmp_path), dry_run=True)

    assert isinstance(launcher.launch(), dict)
    assert launcher.runner.history[0][:4] == ["gcloud", "compute", "instances", "create"]
    assert launcher.runner.history[1][:3] == ["gcloud", "compute", "ssh"]
    assert isinstance(launcher.status(), dict)
    assert launcher.runner.history[2][:4] == ["gcloud", "compute", "instances", "describe"]
    assert isinstance(launcher.sync(), dict)
    assert launcher.runner.history[3][:3] == ["gcloud", "compute", "ssh"]
    assert launcher.runner.history[4][:3] == ["gcloud", "storage", "rsync"]


@pytest.mark.parametrize(("delete_on_stop", "expected_verb"), [(True, "delete"), (False, "stop")])
def test_stop_downloads_outputs_before_vm_teardown(
    tmp_path: Path, delete_on_stop: bool, expected_verb: str
) -> None:
    """Verify ``stop()`` syncs remote->GCS->local BEFORE calling ``delete`` or ``stop``."""
    launcher = GcpLauncher(
        config=_make_config(tmp_path, delete_on_stop=delete_on_stop), dry_run=True
    )
    assert isinstance(launcher.stop(), dict)
    assert [cmd[:3] for cmd in launcher.runner.history] == [
        ["gcloud", "compute", "ssh"],
        ["gcloud", "storage", "rsync"],
        ["gcloud", "compute", "instances"],
    ]
    assert launcher.runner.history[2][3] == expected_verb


def test_stop_aborts_vm_deletion_when_sync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify VM is NOT stopped or deleted when ``sync()`` raises ``CloudToolError``."""
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    executed: list[list[str]] = []

    def _fail_on_sync(cmd: list[str], *_a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        executed.append(list(cmd))
        if kw.get("check"):
            raise subprocess.CalledProcessError(1, cmd, stderr="rsync failed")
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="err")

    monkeypatch.setattr(subprocess, "run", _fail_on_sync)
    launcher = GcpLauncher(config=_make_config(tmp_path, delete_on_stop=True), dry_run=False)
    with pytest.raises(CloudToolError):
        launcher.stop()
    assert all(cmd[:3] != ["gcloud", "compute", "instances"] for cmd in executed)


def test_sigint_during_launch_handles_130_exit_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SIGINT + SSH exit 130 runs ``stop()``, returns interrupted, and restores signals."""
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    executed: list[list[str]] = []
    train_captured: list[bool] = []

    def _run_sigint(cmd: list[str], *_a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        executed.append(list(cmd))
        if not train_captured and cmd[:3] == ["gcloud", "compute", "ssh"]:
            is_captured = bool(kw.get("capture_output")) or kw.get("stdout") == subprocess.PIPE
            train_captured.append(is_captured)
            os.kill(os.getpid(), signal.SIGINT)
            if kw.get("check"):
                raise subprocess.CalledProcessError(130, cmd)
            return subprocess.CompletedProcess(args=cmd, returncode=130, stdout=None, stderr=None)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _run_sigint)
    prev_int = signal.signal(signal.SIGINT, _sentinel_sigint)
    prev_term = signal.signal(signal.SIGTERM, _sentinel_sigterm)
    try:
        launcher = GcpLauncher(config=_make_config(tmp_path, delete_on_stop=True), dry_run=False)
        result = launcher.launch()
        assert signal.getsignal(signal.SIGINT) is _sentinel_sigint
        assert signal.getsignal(signal.SIGTERM) is _sentinel_sigterm
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
    assert result.get("interrupted") is True and train_captured == [False]
    assert (executed[0][3], executed[4][3], len(executed)) == ("create", "delete", 5)
