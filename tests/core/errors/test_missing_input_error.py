"""Unit tests for MissingInputError (Section 9.6)."""

import pytest

from helion.core.errors.missing_input_error import MissingInputError
from helion.core.errors.node_error import NodeError


def test_missing_input_error_semantics() -> None:
    """Requirement: §9.6 MissingInputError — inherits from NodeError and preserves message."""
    assert issubclass(MissingInputError, NodeError)
    msg = "model.lm_head, input 'hidden_states': required input is missing"

    with pytest.raises(MissingInputError) as direct:
        raise MissingInputError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise MissingInputError(msg)
    assert isinstance(base.value, MissingInputError)
    assert str(base.value) == msg
