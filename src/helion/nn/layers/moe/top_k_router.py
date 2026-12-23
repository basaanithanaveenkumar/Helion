"""DeepSeek-V3 style top-k sigmoid router with auxiliary-loss-free bias balancing."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("top_k_router")
class TopKRouter(nn.Module):
    """Routes each token to ``top_k`` experts using sigmoid affinities + non-grad bias."""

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
    expert_bias: Tensor

    def __init__(self, model_dim: int, num_experts: int, top_k: int) -> None:
        """Validate ``1 <= top_k <= num_experts`` and register non-gradient ``expert_bias``."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}.")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, {num_experts}].")
        self.model_dim = model_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(model_dim, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts), persistent=True)

    def update_bias(self, load: Tensor, rate: float) -> None:
        """Adjust ``expert_bias`` under ``torch.no_grad()`` toward uniform target load."""
        if rate < 0.0:
            raise ValueError(f"rate must be >= 0, got {rate}.")
        if load.shape != (self.num_experts,):
            raise ValueError(f"Expected load shape ({self.num_experts},), got {tuple(load.shape)}.")
        with torch.no_grad():
            target = 1.0 / self.num_experts
            error = target - load.to(device=self.expert_bias.device, dtype=self.expert_bias.dtype)
            self.expert_bias.add_(rate * torch.sign(error))

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        """Return ``{"router_logits", "gates", "indices", "expert_load"}``."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected tokens of shape (B, T, {self.model_dim}), got {tuple(tokens.shape)}."
            )
        # Step 1: compute raw router logits and sigmoid affinities.
        router_logits = self.gate(tokens)  # (B, T, E) linear
        affinities = torch.sigmoid(router_logits.float())  # (B, T, E) sigmoid affinities
        # Step 2: select top-k using biased scores, but gather unbiased affinities for gates.
        biased_scores = affinities + self.expert_bias.float()  # (B, T, E) bias for selection only
        _, indices = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (B, T, K)
        selected = torch.gather(affinities, dim=-1, index=indices)  # (B, T, K)
        gates = (selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(
            dtype=tokens.dtype
        )  # (B, T, K) normalized gates
        # Step 3: compute fraction of token-assignments landing on each expert.
        flat_idx = indices.reshape(-1)  # (B * T * K,)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).float()  # (E,)
        expert_load = counts / counts.sum().clamp_min(1.0)  # (E,)
        return {
            "router_logits": router_logits,
            "gates": gates,
            "indices": indices,
            "expert_load": expert_load,
        }
