"""Periodic, latest, and best-metric checkpoint manager."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml


def _sanitize_name(metric_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", metric_name).strip("_")


class CheckpointManager:
    """Persists step checkpoints, ``latest.pt``, ``resolved_config.yaml``, and ``best_*.pt``."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        best_metrics: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize checkpoint directory and best-metric tracking modes (``min``/``max``)."""
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_metrics: dict[str, str] = {}
        for name, mode in (best_metrics or {}).items():
            if mode not in ("min", "max"):
                raise ValueError(f"Mode for metric '{name}' must be 'min' or 'max', got {mode!r}.")
            self.best_metrics[name] = mode
        self.best_values: dict[str, float] = {}

    def _atomic_save(self, payload: dict[str, Any], target: Path) -> None:
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(target)

    def _atomic_hardlink_or_save(
        self, src: Path, target: Path, payload: dict[str, Any]
    ) -> None:
        """Atomically hardlink ``target`` to ``src``; fall back to full save on ``OSError``."""
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            tmp.unlink(missing_ok=True)
            os.link(src, tmp)
            tmp.replace(target)
        except OSError:
            tmp.unlink(missing_ok=True)
            self._atomic_save(payload, target)

    def save_step(
        self,
        step: int,
        state: dict[str, Any],
        resolved_config: dict[str, Any] | None = None,
    ) -> Path:
        """Save ``step_XXXXXXX.pt``, ``latest.pt``, and optional ``resolved_config.yaml``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        payload = {**state, "step": step, "best_values": dict(self.best_values)}
        step_path = self.ckpt_dir / f"step_{step:07d}.pt"
        latest_path = self.ckpt_dir / "latest.pt"
        self._atomic_save(payload, step_path)
        self._atomic_hardlink_or_save(step_path, latest_path, payload)
        if resolved_config is not None:
            cfg_path = self.ckpt_dir / "resolved_config.yaml"
            tmp_cfg = cfg_path.with_suffix(".yaml.tmp")
            tmp_cfg.write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")
            tmp_cfg.replace(cfg_path)
        return step_path

    def save_named(
        self,
        filename: str,
        step: int,
        state: dict[str, Any],
    ) -> Path:
        """Atomically save a named checkpoint (e.g. ``pre_decay.pt``) for micro-anneal branching."""
        payload = {**state, "step": step, "best_values": dict(self.best_values)}
        target = self.ckpt_dir / filename
        self._atomic_save(payload, target)
        return target

    def update_best(
        self,
        metrics: dict[str, float],
        step: int,
        state: dict[str, Any],
    ) -> list[Path]:
        """Save ``best_<sanitized_metric>.pt`` for every tracked metric that improved."""
        improved_items: list[tuple[str, float]] = []
        for name, mode in self.best_metrics.items():
            if name not in metrics:
                continue
            val = float(metrics[name])
            prev = self.best_values.get(name)
            improved = (
                prev is None
                or (mode == "min" and val < prev)
                or (mode == "max" and val > prev)
            )
            if improved:
                self.best_values[name] = val
                improved_items.append((name, val))
        if not improved_items:
            return []
        saved: list[Path] = []
        first_path: Path | None = None
        for name, val in improved_items:
            payload = {
                **state,
                "step": step,
                "best_metric_name": name,
                "best_metric_value": val,
                "best_values": dict(self.best_values),
            }
            best_path = self.ckpt_dir / f"best_{_sanitize_name(name)}.pt"
            if first_path is None:
                self._atomic_save(payload, best_path)
                first_path = best_path
            else:
                # Hardlink multiple metrics improving on the same step to avoid N× disk writes.
                self._atomic_hardlink_or_save(first_path, best_path, payload)
            saved.append(best_path)
        return saved

    def load(self, path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
        """Load and return a saved checkpoint dictionary."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        state: dict[str, Any] = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        if isinstance(state.get("best_values"), dict):
            self.best_values.update({str(k): float(v) for k, v in state["best_values"].items()})
        return state

    def latest_path(self) -> Path | None:
        """Return ``<ckpt_dir>/latest.pt`` if it exists, otherwise ``None``."""
        path = self.ckpt_dir / "latest.pt"
        return path if path.is_file() else None
