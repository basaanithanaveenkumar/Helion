"""Writes a self-contained ``full_config.yaml`` snapshot capturing an entire training run."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from loguru import logger

from helion.core.builder import _StrictSafeLoader
from helion.logging_utils.model_summary_logger import ModelSummaryLogger
from helion.training.engine.train_config import TrainConfig

_DATASET_MODE_MIX: dict[str, str] = {
    "full_pretrain": "configs/data/mixes/pretrain.yaml",
    "mini_pretrain": "configs/data/mixes/pretrain_mini.yaml",
    "smoke_pretrain": "configs/data/mixes/smoke_pretrain.yaml",
}


def _load_yaml_optional(path: str | Path | None) -> Any:
    """Load a YAML file with ``_StrictSafeLoader``, returning ``None`` if absent or unreadable."""
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    try:
        return yaml.load(target.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    except Exception as exc:
        logger.warning("Failed to parse config YAML '{}' for snapshot: {}", target, exc)
        return None


def _run_git_cmd(args: list[str]) -> str | None:
    """Run a read-only git command with a short timeout, returning ``None`` on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        value = proc.stdout.strip()
        return value or None
    except Exception:
        return None


def _git_info() -> tuple[str | None, str | None]:
    """Return ``(short_commit_sha, branch_name)`` for the current working tree."""
    return _run_git_cmd(["rev-parse", "--short", "HEAD"]), _run_git_cmd(
        ["rev-parse", "--abbrev-ref", "HEAD"]
    )


class RunConfigSnapshotter:
    """Serializes training, model, data, metrics, logging, and runtime metadata to YAML."""

    def __init__(
        self,
        output_dir: str | Path,
        config: TrainConfig,
        model: nn.Module,
        device: torch.device,
        total_steps: int | None = None,
        domain_names: Mapping[int, str] | None = None,
        dataset_unique_tokens: int | None = None,
        logging_config_path: str | Path | None = None,
    ) -> None:
        """Bind run context needed to assemble a reproducible ``full_config.yaml``."""
        self.output_dir = Path(output_dir)
        self.config = config
        self.model = model
        self.device = device
        self.total_steps = total_steps
        self.domain_names = dict(domain_names or {})
        self.dataset_unique_tokens = dataset_unique_tokens
        self.logging_config_path = Path(logging_config_path) if logging_config_path else None

    def _resolve_mix_path(self) -> str:
        """Resolve the active data mix YAML path from ``dataset_mode`` or ``data_mix_config``."""
        mode = self.config.dataset_mode
        if mode is not None and mode in _DATASET_MODE_MIX:
            return _DATASET_MODE_MIX[mode]
        return self.config.data_mix_config

    def _build_parameter_summary(self) -> dict[str, Any]:
        """Build unique parameter totals and per-module counts from ``self.model``."""
        grouped = ModelSummaryLogger.summarize_parameters(self.model)
        total_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_non_trainable = sum(
            p.numel() for p in self.model.parameters() if not p.requires_grad
        )
        return {
            "total_trainable": total_trainable,
            "total_non_trainable": total_non_trainable,
            "total_unique": total_trainable + total_non_trainable,
            "modules": {
                name: {"trainable": tr, "non_trainable": fr}
                for name, (tr, fr) in grouped.items()
            },
        }

    def _build_data_section(self, mix_path: str) -> dict[str, Any]:
        """Assemble dataset, loader, cache, and token-throughput parameters."""
        return {
            "source_path": mix_path,
            "dataset_mode": self.config.dataset_mode,
            "config": _load_yaml_optional(mix_path),
            "train_cache_dir": self.config.train_cache_dir,
            "val_cache_dir": self.config.val_cache_dir,
            "tokenizer_path": self.config.tokenizer_path,
            "seq_len": self.config.seq_len,
            "batch_size": self.config.batch_size,
            "grad_accum_steps": self.config.grad_accum_steps,
            "tokens_per_step": (
                self.config.batch_size * self.config.grad_accum_steps * self.config.seq_len
            ),
            "use_rolling_cache": self.config.use_rolling_cache,
            "rolling_budget_gb": self.config.rolling_budget_gb,
            "rolling_shard_tokens": self.config.rolling_shard_tokens,
            "dataset_unique_tokens": self.dataset_unique_tokens,
            "domain_names": {int(k): str(v) for k, v in self.domain_names.items()},
        }

    def _build_runtime_section(self) -> dict[str, Any]:
        """Assemble device, step horizon, git revision, and UTC timestamp metadata."""
        git_commit, git_branch = _git_info()
        return {
            "device": str(self.device),
            "total_steps": self.total_steps,
            "git_commit": git_commit,
            "git_branch": git_branch,
            "saved_at_utc": datetime.now(UTC).isoformat(),
        }

    def build_payload(self) -> dict[str, Any]:
        """Assemble the full run snapshot dictionary ready for ``yaml.safe_dump``."""
        mix_path = self._resolve_mix_path()
        return {
            "training": self.config.model_dump(by_alias=True),
            "model": {
                "source_path": self.config.model_config_path,
                "config": _load_yaml_optional(self.config.model_config_path),
                "parameter_summary": self._build_parameter_summary(),
            },
            "data": self._build_data_section(mix_path),
            "metrics": {
                "source_path": self.config.metrics_config,
                "config": _load_yaml_optional(self.config.metrics_config),
            },
            "logging": {
                "source_path": str(self.logging_config_path) if self.logging_config_path else None,
                "config": _load_yaml_optional(self.logging_config_path),
            },
            "runtime": self._build_runtime_section(),
        }

    def write(self, filename: str = "full_config.yaml") -> Path:
        """Atomically write the snapshot YAML into ``output_dir/filename``."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / filename
        tmp = target.with_suffix(".yaml.tmp")
        try:
            tmp.write_text(
                yaml.safe_dump(self.build_payload(), sort_keys=False), encoding="utf-8"
            )
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        logger.info("Saved full run config snapshot -> {}", target)
        return target
