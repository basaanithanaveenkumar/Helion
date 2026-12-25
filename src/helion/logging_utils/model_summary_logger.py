"""Logs YAML-formatted training hyperparameters and grouped module parameter counts."""

import torch.nn as nn
import yaml
from loguru import logger

from helion.training.engine.train_config import TrainConfig


class ModelSummaryLogger:
    """Emits startup training hyperparameters and per-module trainable/frozen param counts."""

    @staticmethod
    def summarize_parameters(model: nn.Module) -> dict[str, tuple[int, int]]:
        """Return ``{module_name: (trainable_count, non_trainable_count)}`` for top children."""
        summary: dict[str, tuple[int, int]] = {}
        children = list(model.named_children())
        if not children:
            children = [("model", model)]
        for name, mod in children:
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in mod.parameters() if not p.requires_grad)
            summary[name] = (trainable, frozen)
        return summary

    @classmethod
    def log_startup(cls, model: nn.Module, config: TrainConfig) -> None:
        """Log YAML hyperparameters and grouped module parameter counts via loguru."""
        hp_yaml = yaml.safe_dump(config.model_dump(by_alias=True), sort_keys=False).rstrip()
        logger.info(f"Training hyperparameters (YAML):\n{hp_yaml}")
        grouped = cls.summarize_parameters(model)
        total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        lines = ["Model parameter summary by module:"]
        for name, (tr, fr) in grouped.items():
            lines.append(f"  {name}: trainable={tr:,} | non_trainable={fr:,}")
        lines.append(
            f"  TOTAL: trainable={total_trainable:,} | non_trainable={total_frozen:,} | "
            f"all={total_trainable + total_frozen:,}"
        )
        logger.info("\n".join(lines))
