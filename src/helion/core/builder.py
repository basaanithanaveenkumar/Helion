"""Helpers for building registered Helion components from config dicts and YAML."""

from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAYERS, Registry


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""


def _construct_strict_mapping(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigSchemaError(
                f"Duplicate YAML key '{key}' at line {key_node.start_mark.line + 1}."
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_strict_mapping,
)


def build_from_config(config: dict[str, Any], registry: Registry = LAYERS) -> Any:
    """Build a component from a validated config dictionary using ``registry``.

    Raises ``ConfigSchemaError`` for malformed configs and ``UnknownTypeError``
    for unregistered component types.
    """
    if not isinstance(config, dict):
        raise ConfigSchemaError(f"Expected config dict, got {type(config).__name__}.")
    try:
        return registry.build(config)
    except TypeError as exc:
        raise ConfigSchemaError(
            f"Invalid config arguments for '{config.get('type')}': {exc}"
        ) from exc


def load_layer_from_yaml(path: str | Path) -> Any:
    """Load a standalone layer YAML file and build it from ``LAYERS``.

    Rejects duplicate YAML keys, non-mapping documents, and invalid configs by
    raising ``ConfigSchemaError``.
    """
    # Import attention package so all built-in layers are registered in LAYERS.
    import helion.nn.layers.attention  # noqa: F401

    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Layer config file not found: {yaml_path}")
    raw_text = yaml_path.read_text(encoding="utf-8")
    try:
        data = yaml.load(raw_text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigSchemaError(
            f"Layer config in {yaml_path} must be a YAML mapping, got {type(data).__name__}."
        )
    return build_from_config(data, registry=LAYERS)
