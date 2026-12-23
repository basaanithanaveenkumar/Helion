"""Unit tests for CycleError (Section 9.6)."""

import pytest

from helion.core.errors.cycle_error import CycleError
from helion.core.errors.node_error import NodeError


def test_cycle_error_semantics() -> None:
    """Requirement: §9.6 CycleError — inherits from NodeError and preserves message."""
    assert issubclass(CycleError, NodeError)
    msg = "classifier.encoder: cycle detected involving node 'attn'"

    with pytest.raises(CycleError) as direct:
        raise CycleError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise CycleError(msg)
    assert isinstance(base.value, CycleError)
    assert str(base.value) == msg
