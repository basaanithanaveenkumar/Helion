"""Default causal LM head: final RMSNorm followed by unbiased linear projection."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@BLOCKS.register("causal_lm_head")
class CausalLmHead(nn.Module):
    """Maps hidden states ``(B, T, model_dim)`` to vocabulary logits ``(B, T, vocab_size)``."""

    input_ports = (PortSpec("hidden_states", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("logits", ("B", "T", "V"), "floating"),)

    def __init__(
        self,
        model_dim: int,
        vocab_size: int,
        tie_weight: nn.Parameter | None = None,
        use_norm: bool = True,
    ) -> None:
        """Initialize optional final RMSNorm and unbiased linear projection (optionally tied)."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        self.model_dim = model_dim
        self.vocab_size = vocab_size
        self.final_norm: RMSNorm | None = RMSNorm(model_dim) if use_norm else None
        self._tied_weight: nn.Parameter | None = tie_weight
        self.lm_head: nn.Linear | None = (
            None if tie_weight is not None else nn.Linear(model_dim, vocab_size, bias=False)
        )

    @property
    def weight(self) -> Tensor:
        """Return active projection weight (tied or untied) for fused linear cross-entropy."""
        if self._tied_weight is not None:
            return self._tied_weight
        assert self.lm_head is not None
        return self.lm_head.weight

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Return next-token logits of shape ``(B, T, vocab_size)``."""
        # Step 1: apply final RMSNorm unless already normalized by upstream OutputNorm.
        normed = (
            self.final_norm(hidden_states) if self.final_norm is not None else hidden_states
        )  # (B, T, D)
        # Step 2: project to vocabulary logits (tied or untied linear without bias).
        if self._tied_weight is not None:
            return F.linear(normed, self._tied_weight)  # (B, T, vocab_size)
        assert self.lm_head is not None
        return self.lm_head(normed)  # (B, T, vocab_size)
