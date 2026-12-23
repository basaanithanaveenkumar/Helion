"""Registered AdamW optimizer builder with decoupled weight decay parameter groups."""

import torch.nn as nn
from torch.optim import AdamW

from helion.core.registry import OPTIMIZERS


@OPTIMIZERS.register("adamw")
class AdamWBuilder:
    """Constructs ``torch.optim.AdamW`` applying weight decay only to 2D+ parameters."""

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        """Validate and store AdamW hyperparameters."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps

    def build(self, model: nn.Module) -> AdamW:
        """Create an ``AdamW`` optimizer partitioned into decay and no-decay groups."""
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
            raise ValueError("Model has no trainable parameters for AdamWBuilder.")
        return AdamW(groups, lr=self.lr, betas=self.betas, eps=self.eps)
