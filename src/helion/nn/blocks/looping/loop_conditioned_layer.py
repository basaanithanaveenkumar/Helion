"""Dory 2.0 AdaLN-conditioned wrapper block with low-rank residual adapter."""

from typing import Any

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@BLOCKS.register("loop_conditioned_layer")
class LoopConditionedLayer(nn.Module):
    """Wraps a decoder block/operator with zero-init AdaLN modulation and low-rank adapter."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("weights", ("B", "H", "T", "T"), "floating", optional=True),
        PortSpec("attention_logit_max", (), "floating", optional=True),
        PortSpec("act_rms", (), "floating", optional=True),
        PortSpec("act_max_over_rms", (), "floating", optional=True),
        PortSpec("expert_load", ("E",), "floating", optional=True),
        PortSpec("seq_aux_loss", (), "floating", optional=True),
    )

    model_dim: int
    d_cond: int
    low_rank: int

    def __init__(
        self,
        operator: nn.Module,
        model_dim: int,
        d_cond: int = 128,
        low_rank: int = 16,
        eps: float = 1e-6,
    ) -> None:
        """Initialize RMSNorm, zero-init AdaLN projection, and zero-init low-rank adapter."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if low_rank <= 0:
            raise ValueError(f"low_rank must be positive, got {low_rank}.")
        self.operator = operator
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.low_rank = low_rank
        self.norm = RMSNorm(model_dim, eps=eps)
        self.cond_proj = nn.Linear(d_cond, 4 * model_dim, bias=True)
        self.low_rank_down = nn.Linear(model_dim, low_rank, bias=False)
        self.low_rank_up = nn.Linear(low_rank, model_dim, bias=False)
        # Zero-init conditioning and adapter up-projection for exact base residual at step 0.
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)
        nn.init.zeros_(self.low_rank_up.weight)

    def forward(
        self,
        tokens: Tensor,
        cond: Tensor,
        attention_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Modulate input, run wrapped operator, and apply conditioned residual update."""
        # Step 1: pre-normalize tokens and split AdaLN conditioning parameters.
        h = self.norm(tokens)  # (B, T, D)
        params = self.cond_proj(cond)  # (1, 1, 4D)
        in_scale, in_shift, lr_gate, out_scale = params.chunk(4, dim=-1)  # each (1, 1, D)
        # Step 2: apply affine modulation and gated low-rank residual adapter.
        lr_hidden = self.low_rank_down(h)  # (B, T, R)
        lr_delta = self.low_rank_up(lr_hidden)  # (B, T, D)
        h_mod = h * (1.0 + in_scale) + in_shift + lr_gate * lr_delta  # (B, T, D)
        # Step 3: run wrapped operator and preserve auxiliary/diagnostic outputs if dict.
        raw_out = self.operator(h_mod, attention_mask=attention_mask)
        result: dict[str, Any] = {}
        if isinstance(raw_out, dict):
            op_out = raw_out["output"]  # (B, T, D)
            for key, value in raw_out.items():
                if key != "output":
                    result[key] = value
        else:
            op_out = raw_out  # (B, T, D)
        # Step 4: apply conditioned residual scaling around operator output.
        result["output"] = tokens + (1.0 + out_scale) * op_out  # (B, T, D)
        return result
