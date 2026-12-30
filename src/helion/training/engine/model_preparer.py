"""Moves a model to its target device, precision, attention, checkpointing, and TBPTT mode."""

import torch
import torch.nn as nn

from helion.training.engine.train_config import TrainConfig


class ModelPreparer:
    """Applies runtime precision, FlashAttention, gradient checkpointing, and TBPTT settings."""

    @staticmethod
    def prepare(model: nn.Module, config: TrainConfig, device: torch.device) -> nn.Module:
        """Return ``model`` configured on ``device`` according to ``config``."""
        if config.pure_bf16 and config.precision != "bf16":
            raise ValueError(
                f"pure_bf16=True requires precision='bf16', got {config.precision!r}."
            )
        moved = (
            model.to(device=device, dtype=torch.bfloat16)
            if config.pure_bf16
            else model.to(device)
        )
        if config.flash_attention is not None:
            for mod in moved.modules():
                dispatch = getattr(mod, "fa_dispatch", None)
                if dispatch is not None:
                    dispatch.mode = config.flash_attention
                    dispatch.backend = dispatch.select_backend(
                        device, mode=config.flash_attention, layer_name=dispatch.layer_name
                    )
        if hasattr(moved, "set_gradient_checkpointing"):
            moved.set_gradient_checkpointing(  # type: ignore[operator]
                config.use_gradient_checkpointing, config.checkpoint_every_n_layers
            )
        else:
            for attr in ("use_gradient_checkpointing", "checkpoint_every_n_layers"):
                if hasattr(moved, attr):
                    setattr(moved, attr, getattr(config, attr))
        for mod in moved.modules():
            if hasattr(mod, "truncated_bptt_steps"):
                mod.truncated_bptt_steps = config.truncated_bptt_steps  # type: ignore[assignment]
        return moved
