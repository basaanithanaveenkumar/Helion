"""Unit tests for HierarchyError (Section 9.6)."""

import pytest

from helion.core.errors.hierarchy_error import HierarchyError
from helion.core.errors.node_error import NodeError


def test_hierarchy_error_semantics() -> None:
    """Requirement: §9.6 HierarchyError — inherits from NodeError and preserves message."""
    assert issubclass(HierarchyError, NodeError)
    msg = "model.norm: model cannot contain bare layer 'rms_norm' unless in direct_layers"

    with pytest.raises(HierarchyError) as direct:
        raise HierarchyError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise HierarchyError(msg)
    assert isinstance(base.value, HierarchyError)
    assert str(base.value) == msg
