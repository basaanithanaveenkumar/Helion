"""Moves a model to its target device, precision, attention, checkpointing, TBPTT, and compile."""

import torch
import torch.nn as nn
from loguru import logger

from helion.training.engine.train_config import TrainConfig


class ModelPreparer:
    """Applies precision, FlashAttention, checkpointing, TBPTT, replay, and ``torch.compile``."""

    @staticmethod
    def _apply_compile(moved: nn.Module) -> None:
        """Compile model stages in-place (preserving state_dict keys and dynamic loop counts)."""
        targets: list[tuple[str, nn.Module]] = []
        if hasattr(moved, "core"):
            for name in ("prelude", "core", "coda"):
                sub = getattr(moved, name, None)
                if not isinstance(sub, nn.Module):
                    continue
                inner = getattr(sub, "block", None)
                if name == "core" and isinstance(inner, nn.Module):
                    targets.append(("core.block", inner))
                else:
                    targets.append((name, sub))
        if not targets:
            moved.compile()
            logger.info("Compiled model root with torch.compile (in-place).")
            return
        for _, sub in targets:
            sub.compile()
        logger.info(
            "Compiled model targets {} with torch.compile (in-place).",
            [name for name, _ in targets],
        )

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
            if config.route_replay is not None and hasattr(mod, "route_replay"):
                mod.route_replay = config.route_replay  # type: ignore[assignment]
        # Always defer torch.compile when TorchTitan FP8 is enabled so FP8 converts first.
        fp8_cfg = getattr(config, "torch_titan_fp8", None)
        defer_compile = bool(fp8_cfg and fp8_cfg.enabled)
        if config.use_compile and not defer_compile:
            ModelPreparer._apply_compile(moved)
        return moved
