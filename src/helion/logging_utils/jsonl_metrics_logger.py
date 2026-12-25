"""Append-only JSONL logger for spike provenance, expert arrays, and discrete eval tables."""

import json
from pathlib import Path
from typing import Any


class JsonlMetricsLogger:
    """Persists verbose non-scalar telemetry to JSONL files outside TensorBoard."""

    def __init__(self, path: str | Path) -> None:
        """Ensure parent directory exists for the target JSONL log file."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_event(self, step: int, payload: dict[str, Any]) -> None:
        """Append one JSON object tagged with ``step`` to the JSONL file."""
        record = {"step": step, **payload}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
