"""Unit tests for ConfigSchemaError (Section 9.6)."""

import pytest

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.node_error import NodeError


def test_config_schema_error_semantics() -> None:
    """Requirement: §9.6 ConfigSchemaError — inherits from NodeError and preserves message."""
    assert issubclass(ConfigSchemaError, NodeError)
    msg = "configs/recipes/custom.yaml: unknown key 'extra_field' at line 4"

    with pytest.raises(ConfigSchemaError) as direct:
        raise ConfigSchemaError(msg)
    assert str(direct.value) == msg

    with pytest.raises(NodeError) as base:
        raise ConfigSchemaError(msg)
    assert isinstance(base.value, ConfigSchemaError)
    assert str(base.value) == msg
