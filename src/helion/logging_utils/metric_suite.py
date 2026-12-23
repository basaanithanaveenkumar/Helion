"""Config-driven metric suite dispatching scalars to console and TensorBoard."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import helion.metrics  # noqa: F401
from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@dataclass(frozen=True)
class _MetricSlot:
    """Internal binding of a metric instance with its logging schedule."""

    metric: Metric
    log_console: bool
    log_tensorboard: bool
    every_n_steps: int


class MetricSuite:
    """Builds registered ``METRICS`` from YAML/list config and routes console vs TB scalars."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        """Build metric instances from config entries.

        Raises ``UnknownTypeError`` for unregistered metric types and
        ``ConfigSchemaError`` for malformed entries.
        """
        if not isinstance(entries, list):
            raise ConfigSchemaError("MetricSuite entries must be a list of mappings.")
        self._slots: list[_MetricSlot] = [self._build_slot(entry) for entry in entries]

    def _build_slot(self, entry: dict[str, Any]) -> _MetricSlot:
        if not isinstance(entry, dict):
            raise ConfigSchemaError(f"Metric entry must be a dict, got {type(entry).__name__}.")
        allowed = {"type", "log_console", "log_tensorboard", "every_n_steps", "params"}
        unknown = set(entry) - allowed
        if unknown:
            raise ConfigSchemaError(f"Unknown keys in metric entry: {sorted(unknown)}.")
        type_name = entry.get("type")
        if not isinstance(type_name, str) or not type_name.strip():
            raise ConfigSchemaError("Metric entry requires a non-empty string 'type'.")
        params = entry.get("params") or {}
        if not isinstance(params, dict):
            raise ConfigSchemaError("Metric entry 'params' must be a mapping.")
        every_n = int(entry.get("every_n_steps", 1))
        if every_n < 1:
            raise ConfigSchemaError(f"every_n_steps must be >= 1, got {every_n}.")
        metric = METRICS.build({"type": type_name, **params})
        if not isinstance(metric, Metric):
            raise ConfigSchemaError(f"Registered metric '{type_name}' must subclass Metric.")
        return _MetricSlot(
            metric=metric,
            log_console=bool(entry.get("log_console", False)),
            log_tensorboard=bool(entry.get("log_tensorboard", True)),
            every_n_steps=every_n,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MetricSuite":
        """Load a metric YAML file (mapping with ``metrics: [...]``) and construct a suite."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Metrics config not found: {yaml_path}")
        try:
            data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(data, dict) or "metrics" not in data:
            raise ConfigSchemaError(f"{yaml_path} must be a YAML mapping with top-level 'metrics'.")
        return cls(data["metrics"])

    def start(self) -> None:
        """Start any metrics that maintain background polling threads."""
        for slot in self._slots:
            start_fn = getattr(slot.metric, "start", None)
            if callable(start_fn):
                start_fn()

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Forward ``batch_outputs`` to every configured metric."""
        for slot in self._slots:
            slot.metric.update(batch_outputs)

    def collect(self, step: int) -> tuple[dict[str, float], dict[str, float]]:
        """Collect due metrics at ``step`` and return ``(console_scalars, tb_scalars)``."""
        console: dict[str, float] = {}
        tb: dict[str, float] = {}
        for slot in self._slots:
            if step % slot.every_n_steps != 0:
                continue
            values = slot.metric.compute()
            if slot.log_console:
                console.update(values)
            if slot.log_tensorboard:
                tb.update(values)
            if getattr(slot.metric, "reset_on_collect", True):
                slot.metric.reset()
        return console, tb

    def reset(self) -> None:
        """Reset all metrics in the suite."""
        for slot in self._slots:
            slot.metric.reset()

    def close(self) -> None:
        """Stop any background metric threads (e.g. NVML polling)."""
        for slot in self._slots:
            stop_fn = getattr(slot.metric, "stop", None)
            if callable(stop_fn):
                stop_fn()
