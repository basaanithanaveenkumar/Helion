"""Unit tests for ShapeMismatchError (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError
from helion.core.errors.shape_mismatch_error import ShapeMismatchError


def test_shape_mismatch_error_semantics() -> None:
    """Requirement: §9.6 ShapeMismatchError — inherits from NodeError and preserves message."""
    assert issubclass(ShapeMismatchError, NodeError)
    msg = "classifier.encoder.0.residual, input 'right': expected [B, T, D=64], got [8, 196, 32]"

    with pytest.raises(ShapeMismatchError) as direct:
        raise ShapeMismatchError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise ShapeMismatchError(msg)
    assert isinstance(base.value, ShapeMismatchError)
    assert str(base.value) == msg
