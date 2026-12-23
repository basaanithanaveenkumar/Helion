"""Unit tests for DuplicateNameError (Section 9.6)."""

import pytest

from helion.core.errors.duplicate_name_error import DuplicateNameError
from helion.core.errors.node_error import NodeError


def test_duplicate_name_error_semantics() -> None:
    """Requirement: §9.6 DuplicateNameError — inherits from NodeError and preserves message."""
    assert issubclass(DuplicateNameError, NodeError)
    msg = "Registry 'layers': 'rms_norm' is already registered by RMSNorm"

    with pytest.raises(DuplicateNameError) as direct:
        raise DuplicateNameError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise DuplicateNameError(msg)
    assert isinstance(base.value, DuplicateNameError)
    assert str(base.value) == msg
