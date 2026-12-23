"""Unit tests for UnknownReferenceError (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError
from helion.core.errors.unknown_reference_error import UnknownReferenceError


def test_unknown_reference_error_semantics() -> None:
    """Requirement: §9.6 UnknownReferenceError — inherits from NodeError and preserves message."""
    assert issubclass(UnknownReferenceError, NodeError)
    msg = "model.lm_head, input 'hidden_states': unknown node 'missing_block'"

    with pytest.raises(UnknownReferenceError) as direct:
        raise UnknownReferenceError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise UnknownReferenceError(msg)
    assert isinstance(base.value, UnknownReferenceError)
    assert str(base.value) == msg
