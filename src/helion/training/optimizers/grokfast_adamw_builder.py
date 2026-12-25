"""Registered GrokfastAdamW optimizer builder with decoupled weight decay groups."""

import torch.nn as nn

from helion.core.registry import OPTIMIZERS
from helion.training.optimizers.grokfast_adamw import GrokfastAdamW


@OPTIMIZERS.register("grokfast_adamw")
class GrokfastAdamWBuilder:
    """Constructs ``GrokfastAdamW`` applying weight decay only to 2D+ parameters."""

    def __init__(
        self,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        grokfast_alpha: float = 0.98,
        grokfast_lamb: float = 2.0,
    ) -> None:
        """Validate and store GrokfastAdamW hyperparameters."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if not 0.0 <= grokfast_alpha < 1.0:
            raise ValueError(f"grokfast_alpha must be in [0.0, 1.0), got {grokfast_alpha}.")
        if grokfast_lamb < 0.0:
            raise ValueError(f"grokfast_lamb must be >= 0.0, got {grokfast_lamb}.")
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.grokfast_alpha = grokfast_alpha
        self.grokfast_lamb = grokfast_lamb

    def build(self, model: nn.Module) -> GrokfastAdamW:
        """Create a ``GrokfastAdamW`` optimizer partitioned into decay and no-decay groups."""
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
            raise ValueError("Model has no trainable parameters for GrokfastAdamWBuilder.")
        return GrokfastAdamW(
            groups,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            grokfast_alpha=self.grokfast_alpha,
            grokfast_lamb=self.grokfast_lamb,
        )
