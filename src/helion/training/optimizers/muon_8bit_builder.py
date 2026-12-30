"""Registered 8-bit Muon optimizer builder partitioning hidden 2D matrices from AdamW."""

import torch.nn as nn

from helion.core.registry import OPTIMIZERS
from helion.training.optimizers.muon_8bit import Muon8Bit

# Exclude embeddings, LM heads, low-rank ELR conditioning/gate heads, and MoE routers from
# Muon Newton-Schulz updates so they train smoothly with AdamW instead.
_NON_MUON_TAGS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "mtp_head",
    "head.",
    "loop_conditioner",
    "entry_modulation",
    "adaptive_delta",
    "elr_modulator",
    "attn_cond",
    "ffn_cond",
    "router",
)


@OPTIMIZERS.register("muon_8bit")
class Muon8BitBuilder:
    """Builds ``Muon8Bit`` with int8 momentum for 2D+ hidden weights and int8 AdamW for rest."""

    def __init__(
        self,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        block_size: int = 256,
        use_kahan: bool = False,
    ) -> None:
        """Validate and store 8-bit Muon and auxiliary 8-bit AdamW hyperparameters."""
        if lr <= 0.0 or adamw_lr <= 0.0:
            raise ValueError("lr and adamw_lr must be > 0.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
        if weight_decay < 0.0 or eps <= 0.0 or ns_steps < 1 or block_size < 1:
            raise ValueError("weight_decay >= 0, eps > 0, ns_steps >= 1, block_size >= 1.")
        self.lr, self.momentum, self.nesterov = lr, momentum, nesterov
        self.ns_steps, self.weight_decay = ns_steps, weight_decay
        self.adamw_lr, self.betas, self.eps = adamw_lr, betas, eps
        self.block_size, self.use_kahan = block_size, use_kahan

    def _is_muon_param(self, name: str, param: nn.Parameter) -> bool:
        """Route only hidden >=2D token-mixing weights to Muon (exclude heads, ELR, routers)."""
        if param.ndim < 2:
            return False
        low = name.lower()
        return not any(tag in low for tag in _NON_MUON_TAGS)

    def build(self, model: nn.Module) -> Muon8Bit:
        """Partition ``model`` parameters into Muon, AdamW-decay, and AdamW-no-decay groups."""
        muon_params, decay_params, nodecay_params = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if self._is_muon_param(name, param):
                muon_params.append(param)
            elif param.ndim >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)
        groups = []
        if muon_params:
            groups.append({
                "params": muon_params, "use_muon": True, "lr": self.lr,
                "momentum": self.momentum, "nesterov": self.nesterov,
                "ns_steps": self.ns_steps, "weight_decay": self.weight_decay,
                "block_size": self.block_size, "use_kahan": self.use_kahan,
            })
        if decay_params:
            groups.append({
                "params": decay_params, "use_muon": False, "lr": self.adamw_lr,
                "weight_decay": self.weight_decay, "betas": self.betas, "eps": self.eps,
                "block_size": self.block_size, "use_kahan": self.use_kahan,
            })
        if nodecay_params:
            groups.append({
                "params": nodecay_params, "use_muon": False, "lr": self.adamw_lr,
                "weight_decay": 0.0, "betas": self.betas, "eps": self.eps,
                "block_size": self.block_size, "use_kahan": self.use_kahan,
            })
        if not groups:
            raise ValueError("Model has no trainable parameters for Muon8BitBuilder.")
        return Muon8Bit(
            groups, lr=self.lr, momentum=self.momentum, nesterov=self.nesterov,
            ns_steps=self.ns_steps, weight_decay=self.weight_decay,
            adamw_lr=self.adamw_lr, adamw_betas=self.betas, eps=self.eps,
            block_size=self.block_size, use_kahan=self.use_kahan,
        )
