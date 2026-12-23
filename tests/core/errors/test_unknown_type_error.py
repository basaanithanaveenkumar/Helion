"""Unit tests for UnknownTypeError (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError
from helion.core.errors.unknown_type_error import UnknownTypeError


def test_unknown_type_error_semantics() -> None:
    """Requirement: §9.6 UnknownTypeError — inherits from NodeError and preserves message."""
    assert issubclass(UnknownTypeError, NodeError)
    msg = "model.custom_layer: unknown node type 'unregistered_op'"

    with pytest.raises(UnknownTypeError) as direct:
        raise UnknownTypeError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise UnknownTypeError(msg)
    assert isinstance(base.value, UnknownTypeError)
    assert str(base.value) == msg
