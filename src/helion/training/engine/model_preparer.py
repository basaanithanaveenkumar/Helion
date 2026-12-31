"""Moves a model to its target device, precision, attention, checkpointing, TBPTT, and compile."""

import torch
import torch.nn as nn
from loguru import logger

from helion.training.engine.compile_targets import CompileTargets
from helion.training.engine.deepseek_mtp_attacher import DeepSeekMtpAttacher
from helion.training.engine.train_config import TrainConfig


class ModelPreparer:
    """Applies precision, FlashAttention, checkpointing, TBPTT, replay, and ``torch.compile``."""

    @staticmethod
    def _apply_compile(moved: nn.Module) -> None:
        """Compile attention/SwiGLU leaves in-place (state_dict keys and loop counts unchanged)."""
        if CompileTargets.compile_leaves(moved) > 0:
            return
        moved.compile()
        logger.info("Compiled model root with torch.compile (in-place).")

    @staticmethod
    def _configure_cuda_math(device: torch.device) -> None:
        """Enable TF32 tensor-core math for remaining FP32 matmuls/convs on CUDA."""
        if device.type != "cuda":
            return
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    @staticmethod
    def prepare(model: nn.Module, config: TrainConfig, device: torch.device) -> nn.Module:
        """Return ``model`` configured on ``device`` according to ``config``."""
        ModelPreparer._configure_cuda_math(device)
        if config.pure_bf16 and config.precision != "bf16":
            raise ValueError(
                f"pure_bf16=True requires precision='bf16', got {config.precision!r}."
            )
        moved = (
            model.to(device=device, dtype=torch.bfloat16)
            if config.pure_bf16
            else model.to(device)
        )
        if config.mtp is not None:
            moved = DeepSeekMtpAttacher.attach(moved, config.mtp)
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
