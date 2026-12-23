"""Unit tests for Helion's component Registry, StrictModel, and core error types."""

import pydantic
import pytest

import helion.nn.layers.attention  # noqa: F401
from helion.core.errors import (
    ConfigSchemaError,
    DuplicateNameError,
    NodeError,
    UnknownTypeError,
)
from helion.core.registry import LAYERS, Registry
from helion.core.strict_model import StrictModel


class _SampleComponent:
    """Minimal component used to test isolated Registry instances."""

    def __init__(self, width: int = 4, active: bool = True) -> None:
        self.width = width
        self.active = active


class _SampleConfig(StrictModel):
    """Minimal StrictModel schema for testing extra-key rejection and immutability."""

    width: int
    mode: str = "fast"


def test_error_hierarchy_inherits_from_node_error() -> None:
    """Spec §5 (Core Registry & Config Errors): all custom errors inherit from NodeError."""
    assert issubclass(NodeError, Exception)
    assert issubclass(DuplicateNameError, NodeError)
    assert issubclass(UnknownTypeError, NodeError)
    assert issubclass(ConfigSchemaError, NodeError)


def test_register_and_get_returns_original_class() -> None:
    """Spec §5 (Registry): @reg.register(name) stores and returns the class unchanged."""
    reg = Registry("unit_test_layers")
    assert reg.name == "unit_test_layers"

    decorated = reg.register("sample")(_SampleComponent)
    assert decorated is _SampleComponent
    assert reg.get("sample") is _SampleComponent


def test_contains_and_sorted_names() -> None:
    """Spec §5 (Registry): __contains__ and names() report registered items in sorted order."""
    reg = Registry("ordered_test")
    assert reg.names() == ()
    assert "alpha" not in reg
    assert 123 not in reg
    assert None not in reg

    @reg.register("zeta")
    class _Zeta:
        pass

    @reg.register("alpha")
    class _Alpha:
        pass

    @reg.register("mu")
    class _Mu:
        pass

    assert "alpha" in reg
    assert "zeta" in reg
    assert "beta" not in reg
    assert reg.names() == ("alpha", "mu", "zeta")


def test_register_duplicate_raises_duplicate_name_error() -> None:
    """Spec §5 (Registry): registering an existing name raises DuplicateNameError."""
    reg = Registry("dup_test")
    reg.register("item")(_SampleComponent)

    with pytest.raises(DuplicateNameError):

        @reg.register("item")
        class _OtherComponent:
            pass

    assert reg.get("item") is _SampleComponent


def test_get_unknown_raises_unknown_type_error() -> None:
    """Spec §5 (Registry): looking up an unregistered name raises UnknownTypeError."""
    reg = Registry("lookup_test")
    with pytest.raises(UnknownTypeError):
        reg.get("nonexistent")


def test_build_instantiates_component_without_mutating_config() -> None:
    """Spec §5 (Registry): reg.build(config) constructs component and preserves input dict."""
    reg = Registry("build_test")
    reg.register("sample")(_SampleComponent)

    raw_cfg = {"type": "sample", "width": 16, "active": False}
    instance = reg.build(raw_cfg)

    assert isinstance(instance, _SampleComponent)
    assert instance.width == 16
    assert instance.active is False
    assert raw_cfg == {"type": "sample", "width": 16, "active": False}


@pytest.mark.parametrize(
    "bad_config",
    [
        {},
        {"width": 8},
        {"type": None},
        {"type": 42},
        {"type": ["sample"]},
        {"type": ""},
    ],
)
def test_build_missing_or_invalid_type_raises_config_schema_error(
    bad_config: dict[str, object],
) -> None:
    """Spec §5 (Registry): missing or non-string/empty type raises ConfigSchemaError."""
    reg = Registry("bad_type_test")
    reg.register("sample")(_SampleComponent)

    with pytest.raises(ConfigSchemaError):
        reg.build(bad_config)


def test_build_unknown_type_raises_unknown_type_error() -> None:
    """Spec §5 (Registry): building an unregistered type raises UnknownTypeError."""
    reg = Registry("unknown_build_test")
    with pytest.raises(UnknownTypeError):
        reg.build({"type": "unregistered_layer", "width": 8})


def test_strict_model_forbids_extra_fields_and_is_frozen() -> None:
    """Spec §5 (StrictModel): extra='forbid' rejects unknown keys and frozen=True blocks edits."""
    cfg = _SampleConfig(width=32)
    assert cfg.width == 32
    assert cfg.mode == "fast"

    with pytest.raises(pydantic.ValidationError):
        _SampleConfig(width=32, unknown_option=True)  # type: ignore[call-arg]

    with pytest.raises(pydantic.ValidationError):
        cfg.width = 64  # type: ignore[misc]


def test_global_layers_registry_contains_all_attention_layers() -> None:
    """Spec §1 & §5 (LAYERS): global LAYERS registry includes all four attention layers."""
    expected = {
        "grouped_query_attention",
        "multi_head_latent_attention",
        "rotary_embedding",
        "sliding_window_attention",
    }
    assert expected.issubset(set(LAYERS.names()))
    for name in expected:
        assert name in LAYERS
