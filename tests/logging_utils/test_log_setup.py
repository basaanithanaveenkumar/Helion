"""Unit tests for loguru configure_logging helper (docs/specs/llm_pretrain.md §4 & §5 M4)."""

from pathlib import Path

from loguru import logger

from helion.logging_utils.log_setup import configure_logging


def test_configure_logging_creates_train_log_file(tmp_path: Path) -> None:
    """Requirement: M4 Logging rule — persists loguru logs to <ckpt_dir>/train.log."""
    ckpt_dir = tmp_path / "run_ckpts"
    log_path = configure_logging(ckpt_dir, level="INFO")
    assert log_path == ckpt_dir / "train.log"
    assert ckpt_dir.is_dir()

    logger.info("helion_smoke_step_1 loss=2.345")
    assert log_path.is_file()
    contents = log_path.read_text(encoding="utf-8")
    assert "helion_smoke_step_1 loss=2.345" in contents


def test_configure_logging_reentrant_calls(tmp_path: Path) -> None:
    """Requirement: M4 Logging rule — repeated configure_logging switches sinks cleanly."""
    first_dir = tmp_path / "run_a"
    second_dir = tmp_path / "run_b"
    first_log = configure_logging(first_dir)
    logger.info("message_for_run_a")
    second_log = configure_logging(second_dir)
    logger.info("message_for_run_b")

    assert "message_for_run_a" in first_log.read_text(encoding="utf-8")
    assert "message_for_run_b" in second_log.read_text(encoding="utf-8")
