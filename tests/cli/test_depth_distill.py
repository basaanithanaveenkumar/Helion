"""Unit tests for the helion-depth-distill CLI entry point."""

from pathlib import Path

from helion.cli.depth_distill import _build_parser, main


def test_build_parser_parses_config_and_optional_max_steps() -> None:
    """_build_parser parses required --config and optional --max-steps."""
    parser = _build_parser()

    args_default = parser.parse_args(["--config", "cfg.yaml"])
    assert args_default.config == "cfg.yaml"
    assert args_default.max_steps is None

    args_override = parser.parse_args(["--config", "cfg.yaml", "--max-steps", "5"])
    assert args_override.config == "cfg.yaml"
    assert args_override.max_steps == 5


def test_main_missing_config_exits_nonzero_via_exception_handler(tmp_path: Path) -> None:
    """main returns a non-zero exit code cleanly when --config points to a missing file."""
    missing = str(tmp_path / "does_not_exist.yaml")
    exit_code = main(["--config", missing])
    assert exit_code != 0
