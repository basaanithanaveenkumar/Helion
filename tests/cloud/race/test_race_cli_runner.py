"""Unit tests for RaceCliRunner dry-run and missing-binary handling."""

import pytest

from helion.cloud.race.race_cli_runner import RaceCliRunner
from helion.core.errors.cloud_tool_error import CloudToolError


def test_race_cli_runner_dry_run_records_commands() -> None:
    """dry_run=True records commands without invoking subprocess."""
    runner = RaceCliRunner(dry_run=True)
    rc, out = runner.run(["race", "gpus"])
    assert rc == 0
    assert out == ""
    assert runner.history == [["race", "gpus"]]


def test_race_cli_runner_raises_when_binary_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing CLI binary raises CloudToolError with install hint."""
    monkeypatch.setattr("shutil.which", lambda _name: None)
    runner = RaceCliRunner(dry_run=False)
    with pytest.raises(CloudToolError, match="pip install race-cli"):
        runner.run(["race", "list"])
