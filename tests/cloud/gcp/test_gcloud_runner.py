"""Unit tests for ``GcloudRunner`` dry-run recording and error handling (Spec §5 M5)."""

import shutil
import subprocess
from typing import Any

import pytest

from helion.cloud.gcp.gcloud_runner import GcloudRunner
from helion.core.errors.cloud_tool_error import CloudToolError


def _fake_completed_process(
    command: list[str],
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    **kwargs: Any,
) -> subprocess.CompletedProcess[str]:
    """Simulate ``subprocess.run`` honoring ``check`` and ``capture_output`` flags."""
    if kwargs.get("check") and returncode != 0:
        raise subprocess.CalledProcessError(returncode, command, output=stdout, stderr=stderr)
    captured_stdout: str | None = stdout
    if not kwargs.get("capture_output", True) and kwargs.get("stdout") is None:
        captured_stdout = None
    return subprocess.CompletedProcess(
        args=command,
        returncode=returncode,
        stdout=captured_stdout,  # type: ignore[arg-type]
        stderr=stderr,
    )


def test_dry_run_records_history_without_gcloud_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ``dry_run=True`` records commands and returns ``(0, '')`` without ``gcloud``."""
    monkeypatch.setattr(shutil, "which", lambda _binary: None)

    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess.run must not be called when dry_run=True")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    runner = GcloudRunner(dry_run=True)
    first_cmd = ["gcloud", "compute", "instances", "list"]
    second_cmd = ["gcloud", "storage", "ls", "gs://demo-bucket"]

    first_result = runner.run(first_cmd)
    second_result = runner.run(second_cmd, capture_output=False)

    assert first_result == (0, "")
    assert second_result == (0, "")
    assert runner.history == [first_cmd, second_cmd]


def test_non_dry_run_raises_cloud_tool_error_when_gcloud_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``dry_run=False`` raises ``CloudToolError`` if ``shutil.which('gcloud')`` is None."""
    monkeypatch.setattr(shutil, "which", lambda _binary: None)

    def _forbid_subprocess(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess.run must not execute when gcloud binary is missing")

    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    runner = GcloudRunner(dry_run=False)
    with pytest.raises(CloudToolError):
        runner.run(["gcloud", "version"])


def test_non_dry_run_raises_cloud_tool_error_on_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``dry_run=False`` raises ``CloudToolError`` when ``gcloud`` exits non-zero."""
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")

    def _failing_run(
        cmd: list[str], *_args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return _fake_completed_process(
            cmd,
            returncode=1,
            stdout="",
            stderr="ERROR: (gcloud.compute) Permission denied",
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "run", _failing_run)

    runner = GcloudRunner(dry_run=False)
    with pytest.raises(CloudToolError):
        runner.run(["gcloud", "compute", "instances", "describe", "vm-test"])


def test_non_dry_run_returns_zero_and_stdout_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify successful ``dry_run=False`` execution returns ``(0, stdout)`` (Spec §5 M5)."""
    monkeypatch.setattr(shutil, "which", lambda _binary: "/usr/bin/gcloud")
    invoked: list[list[str]] = []

    def _ok_run(cmd: list[str], *_args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        invoked.append(list(cmd))
        return _fake_completed_process(cmd, returncode=0, stdout="RUNNING", **kwargs)

    monkeypatch.setattr(subprocess, "run", _ok_run)

    runner = GcloudRunner(dry_run=False)
    code, output = runner.run(["gcloud", "compute", "instances", "describe", "vm-test"])
    stream_code, stream_output = runner.run(
        ["gcloud", "compute", "ssh", "vm-test", "--command", "true"],
        capture_output=False,
    )

    assert (code, output) == (0, "RUNNING")
    assert (stream_code, stream_output) == (0, "")
    assert len(invoked) == 2
