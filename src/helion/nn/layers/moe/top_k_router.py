"""Configurable top-k MoE router (sigmoid/softmax scoring, bias/aux_loss/none balancing)."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS

_SCORING_MODES = ("sigmoid", "softmax")
_BALANCING_MODES = ("bias", "aux_loss", "none")


@LAYERS.register("top_k_router")
class TopKRouter(nn.Module):
    """Routes each token to ``top_k`` experts with configurable scoring and balancing."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (
        PortSpec("router_logits", ("B", "T", "E"), "floating"),
        PortSpec("gates", ("B", "T", "K"), "floating"),
        PortSpec("indices", ("B", "T", "K"), "int64"),
        PortSpec("expert_load", ("E",), "floating"),
    )

    model_dim: int
    num_experts: int
    top_k: int
    scoring: str
    balancing: str
    router_z_loss_coeff: float
    expert_bias: Tensor

    def __init__(
        self,
        model_dim: int,
        num_experts: int,
        top_k: int,
        scoring: str = "sigmoid",
        balancing: str = "bias",
        router_z_loss_coeff: float = 0.0,
        routed_scaling_factor: float = 1.0,
        max_loops: int = 1,
    ) -> None:
        """Validate dimensions and routing modes; register non-gradient ``expert_bias``."""
        super().__init__()
        if model_dim <= 0 or num_experts <= 0 or not 1 <= top_k <= num_experts:
            raise ValueError(
                f"Invalid router dims: model_dim={model_dim}, E={num_experts}, top_k={top_k}."
            )
        if scoring not in _SCORING_MODES:
            raise ValueError(f"scoring must be one of {_SCORING_MODES}, got {scoring!r}.")
        if balancing not in _BALANCING_MODES:
            raise ValueError(f"balancing must be one of {_BALANCING_MODES}, got {balancing!r}.")
        if router_z_loss_coeff < 0.0 or routed_scaling_factor <= 0.0 or max_loops < 1:
            raise ValueError("router_z_loss_coeff>=0, routed_scaling_factor>0, max_loops>=1.")
        self.model_dim, self.num_experts, self.top_k = model_dim, num_experts, top_k
        self.scoring, self.balancing = scoring, balancing
        self.router_z_loss_coeff = router_z_loss_coeff
        self.routed_scaling_factor = routed_scaling_factor
        self.max_loops = max_loops
        self.gate = nn.Linear(model_dim, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts), persistent=True)
        if max_loops > 1:
            self.register_buffer(
                "loop_expert_biases", torch.zeros(max_loops, num_experts), persistent=True
            )
        else:
            self.loop_expert_biases: Tensor | None = None

    def update_bias(self, load: Tensor, rate: float, loop_idx: int | None = None) -> None:
        """Adjust ``expert_bias`` (or per-loop bias) toward uniform load under ``no_grad()``."""
        if rate < 0.0:
            raise ValueError(f"rate must be >= 0, got {rate}.")
        if load.shape != (self.num_experts,):
            raise ValueError(f"Expected load shape ({self.num_experts},), got {tuple(load.shape)}.")
        if self.balancing != "bias":
            return
        with torch.no_grad():
            target = (
                self.loop_expert_biases[loop_idx]
                if (loop_idx is not None and self.loop_expert_biases is not None)
                else self.expert_bias
            )
            error = (1.0 / self.num_experts) - load.to(device=target.device, dtype=target.dtype)
            target.add_(rate * torch.sign(error))

    def compute_router_z_loss(self, router_logits: Tensor) -> Tensor:
        """Compute ST-MoE router z-loss in float32: ``coeff * mean(logsumexp(logits)^2)``."""
        if self.router_z_loss_coeff == 0.0:
            return router_logits.new_zeros(())
        log_z = torch.logsumexp(router_logits.float(), dim=-1)  # (B, T)
        return self.router_z_loss_coeff * log_z.pow(2).mean()  # ()

    def forward(self, tokens: Tensor, loop_idx: int | None = None) -> dict[str, Tensor]:
        """Return ``{"router_logits", "gates", "indices", "expert_load"}``."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected tokens of shape (B, T, {self.model_dim}), got {tuple(tokens.shape)}."
            )
        # Step 1: compute raw router logits and scoring affinities in float32.
        router_logits = self.gate(tokens)  # (B, T, E) linear
        logits_fp32 = router_logits.float()  # (B, T, E)
        affinities = (
            torch.sigmoid(logits_fp32)
            if self.scoring == "sigmoid"
            else torch.softmax(logits_fp32, dim=-1)
        )  # (B, T, E)
        # Step 2: select top-k (biased only for aux-loss-free bias balancing).
        active_bias = (
            self.loop_expert_biases[loop_idx]
            if (loop_idx is not None and self.loop_expert_biases is not None)
            else self.expert_bias
        )  # (E,)
        selection_scores = (
            affinities + active_bias.float() if self.balancing == "bias" else affinities
        )  # (B, T, E)
        _, indices = torch.topk(selection_scores, k=self.top_k, dim=-1)  # (B, T, K)
        selected = torch.gather(affinities, dim=-1, index=indices)  # (B, T, K)
        selected_sum = selected.sum(dim=-1, keepdim=True)  # (B, T, 1)
        denom = selected_sum.clamp_min(1e-9)  # (B, T, 1) avoid divide-by-zero
        normed = selected / denom  # (B, T, K)
        scaled = normed * self.routed_scaling_factor  # (B, T, K)
        gates = scaled.to(dtype=tokens.dtype)  # (B, T, K)
        # Step 3: compute fraction of token-assignments landing on each expert.
        flat_idx = indices.reshape(-1)  # (B * T * K,)
        counts_int = torch.bincount(flat_idx, minlength=self.num_experts)  # (E,)
        counts = counts_int.float()  # (E,)
        total_assignments = counts.sum().clamp_min(1.0)  # ()
        expert_load = counts / total_assignments  # (E,)
        return {
            "router_logits": router_logits,
            "gates": gates,
            "indices": indices,
            "expert_load": expert_load,
        }
