"""Unit tests for Section 9.2 PortSpec contract declarations."""

from dataclasses import FrozenInstanceError

import pytest

from helion.core.ports.port_spec import PortSpec


@pytest.mark.parametrize("dtype", ["floating", "int64", "bool"])
def test_port_spec_valid_dtypes_shapes_and_flags(dtype: str) -> None:
    """Requirement: §9.2 PortSpec — accepts floating/int64/bool, symbols, scalars, ellipsis."""
    spec = PortSpec("tokens", ("B", "T", 64), dtype)
    assert spec.name == "tokens"
    assert spec.shape == ("B", "T", 64)
    assert spec.dtype == dtype
    assert spec.optional is False
    assert spec.variadic is False

    scalar_opt = PortSpec("loss", (), "floating", optional=True, variadic=True)
    ellipsis_spec = PortSpec("mask", ("...", "T"), "bool", optional=True)
    assert scalar_opt.shape == () and scalar_opt.optional is True and scalar_opt.variadic is True
    assert ellipsis_spec.shape == ("...", "T")


@pytest.mark.parametrize("bad_name", ["", "   ", "\t\n"])
def test_port_spec_rejects_empty_or_whitespace_name(bad_name: str) -> None:
    """Requirement: §9.2 PortSpec — empty or whitespace port name raises ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        PortSpec(bad_name, ("B",), "floating")


@pytest.mark.parametrize("bad_dtype", ["float32", "bf16", "int32", "uint8", "str", ""])
def test_port_spec_rejects_invalid_dtype_family(bad_dtype: str) -> None:
    """Requirement: §9.2 PortSpec — dtype outside floating/int64/bool raises ValueError."""
    with pytest.raises(ValueError, match="dtype must be"):
        PortSpec("x", ("B",), bad_dtype)


def test_port_spec_is_frozen_dataclass() -> None:
    """Requirement: §9.2 PortSpec — frozen dataclass forbids attribute mutation."""
    spec = PortSpec("hidden", ("B", "T", "D"), "floating")
    with pytest.raises(FrozenInstanceError):
        spec.name = "mutated"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        spec.optional = True  # type: ignore[misc]
