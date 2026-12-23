"""Unit tests for CloudToolError (Section 9.6 & M5)."""

import pytest

from helion.core.errors.cloud_tool_error import CloudToolError
from helion.core.errors.node_error import NodeError


def test_cloud_tool_error_semantics() -> None:
    """Requirement: §9.6 CloudToolError — inherits from NodeError and preserves message."""
    assert issubclass(CloudToolError, NodeError)
    msg = "gcloud compute ssh exited with status 255"

    with pytest.raises(CloudToolError) as direct:
        raise CloudToolError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise CloudToolError(msg)
    assert isinstance(base.value, CloudToolError)
    assert str(base.value) == msg
