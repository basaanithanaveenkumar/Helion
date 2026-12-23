"""Unit tests for UnexpectedInputError (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError
from helion.core.errors.unexpected_input_error import UnexpectedInputError


def test_unexpected_input_error_semantics() -> None:
    """Requirement: §9.6 UnexpectedInputError — inherits from NodeError and preserves message."""
    assert issubclass(UnexpectedInputError, NodeError)
    msg = "model.embedding, input 'extra_tokens': undeclared input"

    with pytest.raises(UnexpectedInputError) as direct:
        raise UnexpectedInputError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise UnexpectedInputError(msg)
    assert isinstance(base.value, UnexpectedInputError)
    assert str(base.value) == msg
