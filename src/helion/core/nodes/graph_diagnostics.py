"""Collects per-layer diagnostics from executed Section 9 GraphModule child nodes."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

_CURRENT_GRAPH_TASK_ID = getattr(torch._C, "_current_graph_task_id", None)


class GraphDiagnostics:
    """Accumulates attention, activation, and MoE load stats across a single forward pass."""

    def __init__(self, collect_diagnostics: bool = True) -> None:
        """Initialize empty diagnostic lists for one forward pass."""
        self.collect_diagnostics: bool = collect_diagnostics
        self.recording: bool = True
        self.reset()

    def reset(self) -> None:
        """Clear collected stats before starting a new forward pass."""
        self.attention_logit_max: list[Tensor] = []
        self.act_rms: list[Tensor] = []
        self.act_max_over_rms: list[Tensor] = []
        self.expert_load: list[Tensor] = []
        self.last_attention_weights: Tensor | None = None
        self.loop_act_rms: list[Tensor] = []
        self.loop_state_delta_norm: list[Tensor] = []

    def record(self, raw: Any) -> None:
        """Extract recognized diagnostic tensors from a child module's mapping output."""
        if not self.recording or not isinstance(raw, Mapping):
            return
        # Never re-record during autograd backward (e.g., checkpoint recomputation).
        if _CURRENT_GRAPH_TASK_ID is not None and _CURRENT_GRAPH_TASK_ID() != -1:
            return
        if isinstance(raw.get("expert_load"), Tensor):
            self.expert_load.append(raw["expert_load"].detach())
        if not self.collect_diagnostics:
            return
        if isinstance(raw.get("attention_logit_max"), Tensor):
            self.attention_logit_max.append(raw["attention_logit_max"].detach())
        if isinstance(raw.get("weights"), Tensor) and raw["weights"].numel() > 0:
            self.last_attention_weights = raw["weights"].detach()
        if isinstance(raw.get("output"), Tensor) and raw["output"].ndim == 3:
            out_fp32 = raw["output"].detach().float()  # (B, T, D)
            mean_sq = out_fp32.pow(2).mean()  # ()
            safe_mean_sq = mean_sq.clamp_min(1e-12)  # ()
            rms = torch.sqrt(safe_mean_sq)  # ()
            peak_abs = out_fp32.abs().max()  # ()
            max_over_rms = peak_abs / rms  # ()
            self.act_rms.append(rms)
            self.act_max_over_rms.append(max_over_rms)

    def record_loop_state(self, state: Tensor, prev_state: Tensor | None = None) -> None:
        """Record detached fp32 RMS of loop ``state`` and ``state - prev_state`` delta."""
        if not self.recording or not self.collect_diagnostics:
            return
        if _CURRENT_GRAPH_TASK_ID is not None and _CURRENT_GRAPH_TASK_ID() != -1:
            return
        state_fp32 = state.detach().float()  # (B, T, D)
        state_mean_sq = state_fp32.pow(2).mean()  # ()
        state_rms = torch.sqrt(state_mean_sq)  # ()
        self.loop_act_rms.append(state_rms)
        if prev_state is not None:
            prev_fp32 = prev_state.detach().float()  # (B, T, D)
            delta_fp32 = state_fp32 - prev_fp32  # (B, T, D)
            delta_mean_sq = delta_fp32.pow(2).mean()  # ()
            delta_rms = torch.sqrt(delta_mean_sq)  # ()
            self.loop_state_delta_norm.append(delta_rms)

    def to_dict(self) -> dict[str, Any]:
        """Return diagnostics dict matching ``HelionLM`` / ``StepRunner`` format."""
        return {
            "attention_logit_max": list(self.attention_logit_max),
            "act_rms": list(self.act_rms),
            "act_max_over_rms": list(self.act_max_over_rms),
            "expert_load": list(self.expert_load),
            "last_attention_weights": self.last_attention_weights,
            "loop_act_rms": list(self.loop_act_rms) if self.loop_act_rms else None,
            "loop_state_delta_norm": (
                list(self.loop_state_delta_norm) if self.loop_state_delta_norm else None
            ),
        }
