"""Unit tests for OutputContractError (Section 9.6)."""

import pytest

from helion.core.errors.node_error import NodeError
from helion.core.errors.output_contract_error import OutputContractError


def test_output_contract_error_semantics() -> None:
    """Requirement: §9.6 OutputContractError — inherits from NodeError and preserves message."""
    assert issubclass(OutputContractError, NodeError)
    msg = "model.block: output keys mismatch; expected ['output'], got ['wrong']"

    with pytest.raises(OutputContractError) as direct:
        raise OutputContractError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise OutputContractError(msg)
    assert isinstance(base.value, OutputContractError)
    assert str(base.value) == msg
