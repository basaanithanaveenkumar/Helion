"""Unit tests for ColabRunner with all subprocess and binary checks mocked."""

import shutil
import subprocess

import pytest

from helion.cloud.colab.colab_runner import ColabRunner
from helion.core.errors.cloud_tool_error import CloudToolError


def test_dry_run_records_history_without_binary_or_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dry_run=True records argv and returns (0, '') even when 'colab' is absent."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    def _forbid_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("subprocess.run must not be called in dry_run mode")

    monkeypatch.setattr(subprocess, "run", _forbid_run)
    runner = ColabRunner(dry_run=True)
    code, out = runner.run(["colab", "--auth=oauth2", "sessions"])
    assert (code, out) == (0, "")
    assert runner.history == [["colab", "--auth=oauth2", "sessions"]]


def test_missing_binary_raises_cloud_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-dry-run raises CloudToolError when shutil.which('colab') returns None."""
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    runner = ColabRunner(dry_run=False)
    with pytest.raises(CloudToolError, match="not found on PATH"):
        runner.run(["colab", "sessions"])


def test_nonzero_exit_raises_cloud_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-zero subprocess return code raises CloudToolError with stderr details."""
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/colab")

    def _fake_fail(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, returncode=1, stdout="", stderr="auth expired")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    runner = ColabRunner(dry_run=False)
    with pytest.raises(CloudToolError, match="auth expired"):
        runner.run(["colab", "sessions"])


def test_forwards_stdin_text_to_subprocess_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """stdin_text and capture_output flags are forwarded directly to subprocess.run."""
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/colab")
    captured: dict[str, object] = {}

    def _fake_ok(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["argv"] = argv
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, returncode=0, stdout="Mounted\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_ok)
    runner = ColabRunner(dry_run=False)
    code, stdout = runner.run(
        ["colab", "exec", "-s", "demo"],
        capture_output=True,
        stdin_text="from google.colab import drive\n",
    )
    assert (code, stdout) == (0, "Mounted\n")
    assert captured["input"] == "from google.colab import drive\n"
    assert captured["capture_output"] is True
    assert captured["text"] is True
