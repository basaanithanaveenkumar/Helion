"""Unit tests for DTypeMismatchError (Section 9.6)."""

import pytest

from helion.core.errors.dtype_mismatch_error import DTypeMismatchError
from helion.core.errors.node_error import NodeError


def test_dtype_mismatch_error_semantics() -> None:
    """Requirement: §9.6 DTypeMismatchError — inherits from NodeError and preserves message."""
    assert issubclass(DTypeMismatchError, NodeError)
    msg = "model.embedding, port 'input_ids': expected dtype 'int64', got 'floating'"

    with pytest.raises(DTypeMismatchError) as direct:
        raise DTypeMismatchError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise DTypeMismatchError(msg)
    assert isinstance(base.value, DTypeMismatchError)
    assert str(base.value) == msg
