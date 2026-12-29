"""Sidecar JSON store for resumable dataloader state and latest checkpoint pointer."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

_FILENAME = "dataloader_state.json"


class DataloaderStateStore:
    """Atomically persists dataloader cursor and ``latest.pt`` step pointer next to checkpoints."""

    def __init__(self, output_dir: str | Path, filename: str = _FILENAME) -> None:
        """Bind output directory and sidecar filename."""
        self.output_dir = Path(output_dir)
        self.path = self.output_dir / filename

    def save(
        self,
        latest_step: int,
        loader_state: dict[str, Any],
        latest_checkpoint: str = "latest.pt",
        phase: str | None = None,
    ) -> Path:
        """Write ``dataloader_state.json`` atomically with cursor and latest checkpoint step."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        producer_state = loader_state.get("producer_state")
        if phase is None:
            is_p2 = isinstance(producer_state, dict) and bool(producer_state.get("phase1_done"))
            phase = "phase2" if is_p2 else "phase1"
        payload: dict[str, Any] = {
            "version": 1,
            "latest_checkpoint": latest_checkpoint,
            "latest_step": int(latest_step),
            "epoch": int(loader_state.get("epoch", 0)),
            "loader_step": int(loader_state.get("step", loader_state.get("offset", 0))),
            "phase": phase,
            "loader_state": dict(loader_state),
            "producer_state": producer_state if isinstance(producer_state, dict) else {},
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    def load(self) -> dict[str, Any] | None:
        """Return parsed sidecar state if present and valid, else ``None``."""
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read dataloader state '{}': {}", self.path, exc)
            return None
        return data if isinstance(data, dict) else None

    def to_loader_state(self, data: dict[str, Any]) -> dict[str, Any]:
        """Convert sidecar payload back to a ``loader.load_state_dict`` mapping."""
        raw_loader_state = data.get("loader_state")
        if isinstance(raw_loader_state, dict):
            return dict(raw_loader_state)
        state: dict[str, Any] = {
            "epoch": int(data.get("epoch", 0)),
            "step": int(data.get("loader_step", 0)),
        }
        producer_state = data.get("producer_state")
        if isinstance(producer_state, dict) and producer_state:
            state["producer_state"] = producer_state
        return state
