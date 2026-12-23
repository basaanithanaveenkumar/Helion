"""Unit tests for ConsoleLogger (docs/specs/llm_pretrain.md §5 M4)."""

from pathlib import Path

from helion.logging_utils.console_logger import ConsoleLogger
from helion.logging_utils.log_setup import configure_logging


def test_console_logger_formats_and_writes_to_train_log(tmp_path: Path) -> None:
    """Requirement: M4 ConsoleLogger — emits formatted step scalars to loguru and train.log."""
    log_path = configure_logging(tmp_path)
    console = ConsoleLogger(prefix="val")
    formatted = console.log_scalars(step=100, scalars={"val/loss": 2.125, "val/bpb": 1.05})

    assert "val" in formatted
    assert "100" in formatted
    assert "val/loss" in formatted
    assert "val/bpb" in formatted

    disk_text = log_path.read_text(encoding="utf-8")
    assert "val/loss" in disk_text
    assert "100" in disk_text


def test_console_logger_empty_scalars_safe(tmp_path: Path) -> None:
    """Requirement: M4 ConsoleLogger — empty scalars dict does not crash."""
    configure_logging(tmp_path)
    console = ConsoleLogger(prefix="train")
    message = console.log_scalars(step=5, scalars={})
    assert isinstance(message, str)
