"""Logs YAML-formatted training hyperparameters and a formatted module parameter table."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import torch.nn as nn
import yaml
from loguru import logger

from helion.training.engine.train_config import TrainConfig


def _group_by_prefix(keys: Sequence[str]) -> dict[str, int]:
    """Count state-dict keys grouped by top-level module prefix."""
    return dict(sorted(Counter(k.split(".", 1)[0] for k in keys).items()))


def _format_key_sample(keys: Sequence[str], limit: int = 20) -> str:
    """Format up to ``limit`` sample keys with a ``... (+N more)`` suffix if truncated."""
    shown = list(keys[:limit])
    extra = len(keys) - len(shown)
    sample = ", ".join(shown)
    return f"{sample}, ... (+{extra} more)" if extra > 0 else sample


class ModelSummaryLogger:
    """Emits startup training hyperparameters and a box-drawn per-module parameter summary."""

    @staticmethod
    def summarize_parameters(model: nn.Module) -> dict[str, tuple[int, int]]:
        """Return ``{module_name: (trainable_count, non_trainable_count)}`` for top children."""
        summary: dict[str, tuple[int, int]] = {}
        children = list(model.named_children()) or [("model", model)]
        for name, mod in children:
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in mod.parameters() if not p.requires_grad)
            summary[name] = (trainable, frozen)
        return summary

    @staticmethod
    def _tied_module_notes(model: nn.Module) -> dict[str, str]:
        """Identify child modules whose parameters share storage with an earlier module."""
        seen: dict[int, str] = {}
        notes: dict[str, str] = {}
        for name, mod in model.named_children():
            ptrs = [p.data_ptr() for p in mod.parameters() if p.numel() > 0]
            if ptrs and all(ptr in seen for ptr in ptrs):
                notes[name] = f"tied -> {seen[ptrs[0]]}"
            else:
                for ptr in ptrs:
                    seen.setdefault(ptr, name)
        return notes

    @classmethod
    def format_table(cls, model: nn.Module) -> str:
        """Render an aligned Unicode box table of module parameter counts."""
        grouped = cls.summarize_parameters(model)
        notes = cls._tied_module_notes(model)
        total_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_fr = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        total_all = max(total_tr + total_fr, 1)

        mod_w = max(12, *(len(n) for n in grouped))
        sep = f"├{'─' * (mod_w + 2)}┼{'─' * 14}┼{'─' * 15}┼{'─' * 8}┼{'─' * 17}┤"
        lines = [
            "Model Parameter Summary",
            f"┌{'─' * (mod_w + 2)}┬{'─' * 14}┬{'─' * 15}┬{'─' * 8}┬{'─' * 17}┐",
            f"│ {'Module':<{mod_w}} │ {'Trainable':>12} │ {'Non-Trainable':>13} │ {'Share':>6} │ {'Note':<15} │",  # noqa: E501
            sep,
        ]
        for name, (tr, fr) in grouped.items():
            note = notes.get(name, "")
            pct = f"{100.0 * (tr + fr) / total_all:5.1f}%"
            lines.append(f"│ {name:<{mod_w}} │ {tr:>12,} │ {fr:>13,} │ {pct:>6} │ {note:<15} │")
        lines.append(sep)
        lines.append(
            f"│ {'TOTAL (uniq)':<{mod_w}} │ {total_tr:>12,} │ {total_fr:>13,} │ {'100.0%':>6} │ {'':<15} │"  # noqa: E501
        )
        lines.append(f"└{'─' * (mod_w + 2)}┴{'─' * 14}┴{'─' * 15}┴{'─' * 8}┴{'─' * 17}┘")
        return "\n".join(lines)

    @classmethod
    def log_startup(cls, model: nn.Module, config: TrainConfig) -> None:
        """Log YAML hyperparameters and formatted module parameter table via loguru."""
        hp_yaml = yaml.safe_dump(config.model_dump(by_alias=True), sort_keys=False).rstrip()
        logger.info(f"Training hyperparameters (YAML):\n{hp_yaml}")
        logger.info(f"\n{cls.format_table(model)}")

    @classmethod
    def log_checkpoint_match(cls, summary: Mapping[str, Any]) -> None:
        """Log matched/missing/mismatched/unexpected checkpoint keys after startup summary."""
        mode = str(summary.get("mode", "checkpoint"))
        path = str(summary.get("path", ""))
        matched = list(summary.get("matched", ()))
        missing = list(summary.get("missing", ()))
        shape_mismatch = list(summary.get("shape_mismatch", ()))
        unexpected = list(summary.get("unexpected", ()))
        total_ckpt = len(matched) + len(shape_mismatch) + len(unexpected)
        total_model = len(matched) + len(missing) + len(shape_mismatch)
        if not unexpected and not shape_mismatch:
            logger.info(
                f"Checkpoint weight check ({mode} from '{path}'): ALL "
                f"{len(matched)}/{total_ckpt} checkpoint weights matched into model "
                f"({len(matched)}/{total_model} model keys loaded; "
                f"{len(missing)} new/missing, 0 shape_mismatch, 0 unexpected)."
            )
        else:
            logger.warning(
                f"Checkpoint weight check ({mode} from '{path}'): "
                f"UNMATCHED CHECKPOINT WEIGHTS DETECTED! "
                f"matched={len(matched)}/{total_ckpt} checkpoint keys, "
                f"shape_mismatch={len(shape_mismatch)}, unexpected={len(unexpected)}, "
                f"missing_model_keys={len(missing)}."
            )
            if unexpected:
                logger.warning(
                    f"Checkpoint unexpected keys ({len(unexpected)}): "
                    f"by_module={_group_by_prefix(unexpected)} | "
                    f"keys=[{_format_key_sample(unexpected)}]"
                )
            if shape_mismatch:
                logger.warning(
                    f"Checkpoint shape_mismatch keys ({len(shape_mismatch)}): "
                    f"by_module={_group_by_prefix(shape_mismatch)} | "
                    f"keys=[{_format_key_sample(shape_mismatch)}]"
                )
        if missing:
            logger.warning(
                f"Checkpoint missing model keys ({len(missing)} initialized fresh): "
                f"by_module={_group_by_prefix(missing)} | "
                f"keys=[{_format_key_sample(missing)}]"
            )
