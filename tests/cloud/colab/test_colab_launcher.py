"""Unit tests for ColabLauncher command builders, lifecycle, and signal trapping."""

import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

from helion.cloud.colab.colab_config import ColabConfig
from helion.cloud.colab.colab_launcher import ColabLauncher
from helion.cloud.colab.colab_runner import ColabRunner
from helion.core.errors.cloud_tool_error import CloudToolError
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAUNCHERS


def test_launcher_registry_and_constructor_validation(tmp_path: Path) -> None:
    """ColabLauncher is registered in LAUNCHERS and validates constructor arguments."""
    assert "colab" in LAUNCHERS
    assert LAUNCHERS.get("colab") is ColabLauncher
    built = LAUNCHERS.build(
        {"type": "colab", "session_name": "reg-test", "local_output_dir": str(tmp_path)}
    )
    assert isinstance(built, ColabLauncher)
    assert built.config.session_name == "reg-test"

    with pytest.raises(ValueError, match="not both"):
        ColabLauncher(config=ColabConfig(), session_name="conflict")
    with pytest.raises(ValueError, match="non-dry-run"):
        ColabLauncher(runner=ColabRunner(dry_run=False), dry_run=True)
    with pytest.raises(ConfigSchemaError):
        LAUNCHERS.build({"type": "colab", "bad_field": 123})


def test_command_builders_include_drive_mount_and_train_copy(tmp_path: Path) -> None:
    """Command builders construct new, drive.mount exec, and train+Drive-sync commands."""
    cfg = ColabConfig(
        session_name="s1",
        gpu="A100",
        high_mem=True,
        local_output_dir=str(tmp_path / "runs"),
    )
    launcher = ColabLauncher(config=cfg, dry_run=True)
    assert launcher.build_new_command() == [
        "colab", "--auth=oauth2", "new", "-s", "s1", "--gpu", "A100", "--high-mem",
    ]
    mount_cmd, code = launcher.build_mount_drive_command()
    assert mount_cmd == ["colab", "--auth=oauth2", "exec", "-s", "s1"]
    assert "drive.mount('/content/drive')" in code

    train_cmd = launcher.build_train_command()
    assert train_cmd[:6] == ["colab", "--auth=oauth2", "ssh", "-s", "s1", "--"]
    shell_body = train_cmd[-1]
    assert "python -m helion.cli.run --config configs/training/pretrain/config.yaml" in shell_body
    assert cfg.drive_output_dir in shell_body

    tpu_cfg = ColabConfig(gpu=None, tpu="v2-8", high_mem=False, save_to_drive=False)
    tpu_launcher = ColabLauncher(config=tpu_cfg, dry_run=True)
    assert "--tpu" in tpu_launcher.build_new_command()
    assert tpu_cfg.drive_output_dir not in tpu_launcher.build_train_command()[-1]


def test_full_launch_lifecycle_order(tmp_path: Path) -> None:
    """launch() executes new -> exec mount -> ssh train -> download -> stop in order."""
    cfg = ColabConfig(session_name="run1", local_output_dir=str(tmp_path / "out"))
    launcher = ColabLauncher(config=cfg, dry_run=True)
    res = launcher.launch()
    assert res == {"session_name": "run1", "interrupted": False}
    verbs = [cmd[2] for cmd in launcher.runner.history]
    assert verbs == ["new", "exec", "ssh", "download", "stop"]
    assert (tmp_path / "out").is_dir()


def _sentinel_int(_signum: int, _frame: object) -> None:
    return None


def _sentinel_term(_signum: int, _frame: object) -> None:
    return None


@pytest.mark.parametrize(
    ("sig", "ssh_rc"),
    [(signal.SIGINT, 130), (signal.SIGTERM, 143)],
)
def test_signal_interrupt_runs_download_then_stop_and_restores_handlers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sig: signal.Signals,
    ssh_rc: int,
) -> None:
    """SIGINT/SIGTERM during ssh triggers download -> stop and restores signal handlers."""
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/colab")
    orig_int = signal.signal(signal.SIGINT, _sentinel_int)
    orig_term = signal.signal(signal.SIGTERM, _sentinel_term)
    try:
        def _fake_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            if "ssh" in argv:
                os.kill(os.getpid(), sig)
                return subprocess.CompletedProcess(argv, ssh_rc, "", "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        cfg = ColabConfig(session_name="intr", local_output_dir=str(tmp_path / f"o_{ssh_rc}"))
        launcher = ColabLauncher(config=cfg, dry_run=False)
        assert launcher.launch() == {"session_name": "intr", "interrupted": True}
        assert [cmd[2] for cmd in launcher.runner.history] == [
            "new", "exec", "ssh", "download", "stop",
        ]
        assert signal.getsignal(signal.SIGINT) is _sentinel_int
        assert signal.getsignal(signal.SIGTERM) is _sentinel_term
    finally:
        signal.signal(signal.SIGINT, orig_int)
        signal.signal(signal.SIGTERM, orig_term)


def test_download_failure_aborts_stop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """If download fails, stop() aborts so the remote Colab runtime is not destroyed."""
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/colab")

    def _fail_download(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        rc = 1 if "download" in argv else 0
        return subprocess.CompletedProcess(argv, rc, "", "network drop")

    monkeypatch.setattr(subprocess, "run", _fail_download)
    cfg = ColabConfig(session_name="keep", local_output_dir=str(tmp_path / "dl_fail"))
    launcher = ColabLauncher(config=cfg, dry_run=False)
    with pytest.raises(CloudToolError, match="download"):
        launcher.stop()
    verbs = [cmd[2] for cmd in launcher.runner.history]
    assert verbs == ["download"]
