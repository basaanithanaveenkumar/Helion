"""Unit tests for LicenseViolationError (Section 9.6)."""

import pytest

from helion.core.errors.license_violation_error import LicenseViolationError
from helion.core.errors.node_error import NodeError


def test_license_violation_error_semantics() -> None:
    """Requirement: §9.6 LicenseViolationError — inherits from NodeError and preserves message."""
    assert issubclass(LicenseViolationError, NodeError)
    msg = "Record 'doc_42' carries non-permissive license 'GPL-3.0'"

    with pytest.raises(LicenseViolationError) as direct:
        raise LicenseViolationError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise LicenseViolationError(msg)
    assert isinstance(base.value, LicenseViolationError)
    assert str(base.value) == msg
