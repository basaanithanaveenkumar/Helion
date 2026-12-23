"""Unit tests for GradientFlowError (Section 9.6 & M4)."""

import pytest

from helion.core.errors.gradient_flow_error import GradientFlowError
from helion.core.errors.node_error import NodeError


def test_gradient_flow_error_semantics() -> None:
    """Requirement: §9.6 GradientFlowError — inherits from NodeError and preserves message."""
    assert issubclass(GradientFlowError, NodeError)
    msg = "GradientFlowProbe: trainable parameter 'orphan_weight' received None gradient"

    with pytest.raises(GradientFlowError) as direct:
        raise GradientFlowError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise GradientFlowError(msg)
    assert isinstance(base.value, GradientFlowError)
    assert str(base.value) == msg
