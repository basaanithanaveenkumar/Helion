"""MMDetection-style component registry for Helion."""

from collections.abc import Callable
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.duplicate_name_error import DuplicateNameError
from helion.core.errors.unknown_type_error import UnknownTypeError


class Registry:
    """Registry mapping string names to component classes or factories."""

    def __init__(self, name: str) -> None:
        """Initialize an empty registry with the given display name."""
        self.name = name
        self._items: dict[str, type[Any]] = {}

    def register(self, name: str) -> Callable[[type[Any]], type[Any]]:
        """Decorator registering a class under ``name``.

        Raises ``DuplicateNameError`` if ``name`` is already registered.
        """
        if not isinstance(name, str) or not name.strip():
            raise ConfigSchemaError(f"Registry '{self.name}': name must be a non-empty string.")

        def decorator(cls: type[Any]) -> type[Any]:
            if name in self._items:
                raise DuplicateNameError(
                    f"Registry '{self.name}': '{name}' is already registered "
                    f"by {self._items[name].__name__}."
                )
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[Any]:
        """Return the registered class for ``name``.

        Raises ``UnknownTypeError`` if ``name`` is not registered.
        """
        if name not in self._items:
            available = ", ".join(self.names()) or "<empty>"
            raise UnknownTypeError(
                f"Registry '{self.name}': unknown type '{name}'. Available: {available}."
            )
        return self._items[name]

    def build(self, config: dict[str, Any]) -> Any:
        """Instantiate a registered component from a config dict containing ``type``.

        Raises ``ConfigSchemaError`` if ``type`` is missing or not a string.
        Raises ``UnknownTypeError`` if the type name is not registered.
        """
        if not isinstance(config, dict):
            raise ConfigSchemaError(
                f"Registry '{self.name}': config must be a dict, got {type(config).__name__}."
            )
        if "type" not in config:
            raise ConfigSchemaError(f"Registry '{self.name}': config is missing required 'type'.")
        type_name = config["type"]
        if not isinstance(type_name, str) or not type_name.strip():
            raise ConfigSchemaError(
                f"Registry '{self.name}': config 'type' must be a non-empty string, "
                f"got {type_name!r}."
            )
        cls = self.get(type_name)
        kwargs = {key: value for key, value in config.items() if key != "type"}
        try:
            return cls(**kwargs)
        except TypeError as exc:
            raise ConfigSchemaError(
                f"Registry '{self.name}': invalid config arguments for '{type_name}': {exc}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        """Return registered component names in sorted order."""
        return tuple(sorted(self._items))

    def __contains__(self, name: object) -> bool:
        """Return whether ``name`` is registered."""
        return name in self._items


LAYERS = Registry("layers")
BLOCKS = Registry("blocks")
MODELS = Registry("models")
LOSSES = Registry("losses")
METRICS = Registry("metrics")
DATASETS = Registry("datasets")
LOADERS = Registry("loaders")
PROCESSORS = Registry("processors")
TOKENIZERS = Registry("tokenizers")
OPTIMIZERS = Registry("optimizers")
SCHEDULES = Registry("schedules")
VISUALIZERS = Registry("visualizers")
LAUNCHERS = Registry("launchers")
