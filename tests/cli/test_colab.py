"""CLI tests for helion-colab entry point."""

from pathlib import Path

import pytest

from helion.cli.colab import main

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("subcmd", "expected_token"),
    [
        ("launch", "colab --auth=oauth2 new"),
        ("status", "colab --auth=oauth2 sessions"),
        ("download", "colab --auth=oauth2 download"),
        ("stop", "colab --auth=oauth2 stop"),
    ],
)
def test_helion_colab_dry_run_subcommands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    subcmd: str,
    expected_token: str,
) -> None:
    """helion-colab launch|status|download|stop --dry-run returns 0 and prints colab cmds."""
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    monkeypatch.chdir(tmp_path)
    code = main([subcmd, "--config", "configs/cloud/colab.yaml", "--dry-run"])
    out = capsys.readouterr().out
    assert code == 0
    assert expected_token in out


def test_helion_colab_invalid_subcommand_exits_nonzero() -> None:
    """Unknown subcommands cause argparse to exit with a non-zero SystemExit code."""
    with pytest.raises(SystemExit) as exc_info:
        main(["invalid-cmd", "--config", "configs/cloud/colab.yaml", "--dry-run"])
    assert exc_info.value.code != 0


def test_helion_colab_missing_config_returns_exit_code_2(tmp_path: Path) -> None:
    """Missing --config file is handled once by ExceptionHandler with exit code 2."""
    code = main(["status", "--config", str(tmp_path / "absent.yaml"), "--dry-run"])
    assert code == 2
