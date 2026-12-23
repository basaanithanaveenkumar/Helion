"""Unit tests for single-site loguru ExceptionHandler."""

from collections.abc import Callable

import pytest
from loguru import logger

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.node_error import NodeError
from helion.logging_utils.exception_handler import ExceptionHandler


def _run_capturing_errors(action: Callable[[], int]) -> tuple[int, list[str]]:
    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="ERROR")
    try:
        code = action()
    finally:
        logger.remove(sink_id)
    return code, messages


def test_run_returns_zero_without_logging_on_success() -> None:
    """ExceptionHandler.run returns 0 and emits no error logs when fn succeeds."""
    code, messages = _run_capturing_errors(lambda: ExceptionHandler.run(lambda: 0, "test"))
    assert code == 0
    assert messages == []


@pytest.mark.parametrize(
    ("exc", "expected_code", "expected_text"),
    [
        (NodeError("broken port"), 2, "[cli] NodeError: broken port"),
        (ConfigSchemaError("bad yaml"), 2, "[cli] ConfigSchemaError: bad yaml"),
        (FileNotFoundError("no file"), 2, "[cli] FileNotFoundError: no file"),
        (ValueError("bad value"), 1, "[cli] ValueError: bad value"),
        (KeyError("unexpected"), 1, "[cli] Unexpected error: 'unexpected'"),
    ],
)
def test_run_maps_exceptions_to_exit_codes_and_logs_once(
    exc: Exception,
    expected_code: int,
    expected_text: str,
) -> None:
    """Each error category maps to exit code 2 or 1 and logs exactly once via loguru."""

    def _raise() -> int:
        raise exc

    code, messages = _run_capturing_errors(lambda: ExceptionHandler.run(_raise, context="cli"))
    assert code == expected_code
    assert len(messages) == 1
    assert expected_text in messages[0]


def test_log_and_format_logs_once_and_returns_formatted_string() -> None:
    """log_and_format emits a single loguru error record and returns the message."""
    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="ERROR")
    try:
        formatted = ExceptionHandler.log_and_format(ValueError("bad arg"), context="helion-run")
    finally:
        logger.remove(sink_id)
    assert formatted == "[helion-run] ValueError: bad arg"
    assert len(messages) == 1
    assert formatted in messages[0]


def test_wrap_decorator_handles_success_and_errors() -> None:
    """ExceptionHandler.wrap decorates CLI functions with single-site error handling."""

    @ExceptionHandler.wrap("wrapped-cli")
    def _cli(fail: str | None = None) -> int:
        if fail == "node":
            raise NodeError("graph cycle")
        if fail == "val":
            raise ValueError("negative step")
        return 0

    assert _cli() == 0
    code_node, msgs_node = _run_capturing_errors(lambda: _cli("node"))
    assert code_node == 2
    assert len(msgs_node) == 1
    code_val, msgs_val = _run_capturing_errors(lambda: _cli("val"))
    assert code_val == 1
    assert len(msgs_val) == 1
