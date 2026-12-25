"""Collects per-layer diagnostics from executed Section 9 GraphModule child nodes."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor


class GraphDiagnostics:
    """Accumulates attention, activation, and MoE load stats across a single forward pass."""

    def __init__(self) -> None:
        """Initialize empty diagnostic lists for one forward pass."""
        self.reset()

    def reset(self) -> None:
        """Clear collected stats before starting a new forward pass."""
        self.attention_logit_max: list[Tensor] = []
        self.act_rms: list[Tensor] = []
        self.act_max_over_rms: list[Tensor] = []
        self.expert_load: list[Tensor] = []
        self.last_attention_weights: Tensor | None = None

    def record(self, raw: Any) -> None:
        """Extract recognized diagnostic tensors from a child module's mapping output."""
        if not isinstance(raw, Mapping):
            return
        if isinstance(raw.get("attention_logit_max"), Tensor):
            self.attention_logit_max.append(raw["attention_logit_max"].detach())
        if isinstance(raw.get("weights"), Tensor) and raw["weights"].numel() > 0:
            self.last_attention_weights = raw["weights"].detach()
        if isinstance(raw.get("expert_load"), Tensor):
            self.expert_load.append(raw["expert_load"].detach())
        if isinstance(raw.get("output"), Tensor) and raw["output"].ndim == 3:
            out_fp32 = raw["output"].detach().float()  # (B, T, D)
            rms = torch.sqrt(out_fp32.pow(2).mean().clamp_min(1e-12))  # ()
            self.act_rms.append(rms)
            self.act_max_over_rms.append(out_fp32.abs().max() / rms)

    def to_dict(self) -> dict[str, Any]:
        """Return diagnostics dict matching ``HelionLM`` / ``StepRunner`` format."""
        return {
            "attention_logit_max": self.attention_logit_max,
            "act_rms": self.act_rms,
            "act_max_over_rms": self.act_max_over_rms,
            "expert_load": self.expert_load,
            "last_attention_weights": self.last_attention_weights,
        }
