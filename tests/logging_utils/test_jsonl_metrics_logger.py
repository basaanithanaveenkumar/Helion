"""Unit tests for JsonlMetricsLogger append-only telemetry logging."""

import json
from pathlib import Path

from helion.logging_utils.jsonl_metrics_logger import JsonlMetricsLogger


def test_jsonl_metrics_logger_appends_records(tmp_path: Path) -> None:
    """Appends one JSON line per event with step metadata."""
    path = tmp_path / "logs" / "spikes.jsonl"
    jlog = JsonlMetricsLogger(path)
    jlog.log_event(100, {"shard_id": 3, "grad_norm": 8.5})
    jlog.log_event(200, {"shard_id": 7, "grad_norm": 9.1})
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0] == {"step": 100, "shard_id": 3, "grad_norm": 8.5}
    assert lines[1]["step"] == 200
