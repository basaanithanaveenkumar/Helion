"""Registered 8-bit AdamW optimizer builder with decoupled weight decay groups."""

import torch.nn as nn

from helion.core.registry import OPTIMIZERS
from helion.training.optimizers.adamw_8bit import AdamW8Bit


@OPTIMIZERS.register("adamw_8bit")
class AdamW8BitBuilder:
    """Constructs ``AdamW8Bit`` applying weight decay only to 2D+ parameters."""

    def __init__(
        self,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        block_size: int = 256,
        use_kahan: bool = False,
    ) -> None:
        """Validate and store 8-bit AdamW hyperparameters."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}.")
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.use_kahan = use_kahan

    def build(self, model: nn.Module) -> AdamW8Bit:
        """Create an ``AdamW8Bit`` optimizer partitioned into decay and no-decay groups."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for param in model.parameters():
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                decay.append(param)
            else:
                no_decay.append(param)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": self.weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        if not groups:
            raise ValueError("Model has no trainable parameters for AdamW8BitBuilder.")
        return AdamW8Bit(
            groups,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            block_size=self.block_size,
            use_kahan=self.use_kahan,
        )
