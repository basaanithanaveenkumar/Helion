"""Unit tests for NodeError base exception (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError


def test_node_error_inheritance_and_message_preservation() -> None:
    """Requirement: §9.6 NodeError — inherits from Exception and preserves str(exc)."""
    assert issubclass(NodeError, Exception)
    msg = "model.encoder.0: base node contract failure"
    err = NodeError(msg)
    assert str(err) == msg

    with pytest.raises(NodeError) as exc_info:
        raise NodeError(msg)
    assert str(exc_info.value) == msg
