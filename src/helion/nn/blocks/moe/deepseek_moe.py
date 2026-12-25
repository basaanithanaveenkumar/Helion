"""DeepSeekMoE block with fine-grained routed experts and shared experts."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.moe.top_k_router import TopKRouter


@BLOCKS.register("deepseek_moe")
class DeepSeekMoE(nn.Module):
    """Combines top-k routed SwiGLU experts with always-on shared SwiGLU experts."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("router_logits", ("B", "T", "E"), "floating"),
        PortSpec("expert_load", ("E",), "floating"),
        PortSpec("seq_aux_loss", (), "floating"),
    )

    def __init__(
        self, model_dim: int, expert_hidden_dim: int, num_routed_experts: int, top_k: int,
        num_shared_experts: int = 1, use_bias: bool = False, dropout: float = 0.0,
        router_scoring: str = "sigmoid", router_balancing: str = "bias",
        router_z_loss_coeff: float = 0.0, routed_scaling_factor: float = 1.0, max_loops: int = 1,
    ) -> None:
        """Validate dimensions and build router, routed experts, and shared experts."""
        super().__init__()
        if num_shared_experts < 0:
            raise ValueError(f"num_shared_experts must be >= 0, got {num_shared_experts}.")
        self.model_dim = model_dim
        self.num_routed_experts = num_routed_experts
        self.num_shared_experts = num_shared_experts
        self.top_k = top_k
        self.dropout = dropout
        self.router = TopKRouter(
            model_dim, num_routed_experts, top_k,
            scoring=router_scoring, balancing=router_balancing,
            router_z_loss_coeff=router_z_loss_coeff,
            routed_scaling_factor=routed_scaling_factor, max_loops=max_loops,
        )
        self.routed_experts = nn.ModuleList(
            [
                SwiGLU(model_dim, expert_hidden_dim, use_bias=use_bias, dropout=dropout)
                for _ in range(num_routed_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                SwiGLU(model_dim, expert_hidden_dim, use_bias=use_bias, dropout=dropout)
                for _ in range(num_shared_experts)
            ]
        )

    def update_router_bias(self, load: Tensor, rate: float) -> None:
        """Delegate auxiliary-loss-free bias update to the internal ``TopKRouter``."""
        self.router.update_bias(load, rate)

    def _compute_seq_aux_loss(self, router_logits: Tensor, indices: Tensor) -> Tensor:
        """Compute sequence-level auxiliary load-balance loss E * sum_i(f_i * P_i)."""
        probs = torch.softmax(router_logits.float(), dim=-1)  # (B, T, E)
        mean_prob = probs.mean(dim=(0, 1))  # (E,)
        one_hot = torch.zeros_like(probs)  # (B, T, E)
        one_hot.scatter_add_(2, indices, torch.ones_like(indices, dtype=probs.dtype))
        frac = one_hot.mean(dim=(0, 1)) / self.top_k  # (E,)
        return self.num_routed_experts * (frac * mean_prob).sum()  # ()

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        """Return ``{"output", "router_logits", "expert_load", "seq_aux_loss"}``."""
        # Step 1: route tokens to top-k experts.
        batch_size, seq_len, model_dim = tokens.shape
        routed = self.router(tokens)
        gates = routed["gates"]  # (B, T, K)
        indices = routed["indices"]  # (B, T, K)
        # Step 2: deterministically dispatch tokens per expert using index_select/index_add.
        flat_tokens = tokens.reshape(-1, model_dim)  # (N, D)
        flat_indices = indices.reshape(-1, self.top_k)  # (N, K)
        flat_gates = gates.reshape(-1, self.top_k)  # (N, K)
        routed_out = torch.zeros_like(flat_tokens)  # (N, D)
        for expert_id, expert in enumerate(self.routed_experts):
            tok_pos, slot_pos = torch.where(flat_indices == expert_id)
            if tok_pos.numel() == 0:
                continue
            expert_in = flat_tokens.index_select(0, tok_pos)  # (M, D)
            expert_y = expert(expert_in)  # (M, D)
            weight = flat_gates[tok_pos, slot_pos].unsqueeze(-1)  # (M, 1)
            routed_out.index_add_(0, tok_pos, (expert_y * weight).to(dtype=routed_out.dtype))
        output = routed_out.view(batch_size, seq_len, model_dim)  # (B, T, D)
        # Step 3: add always-on shared expert outputs and compute sequence aux loss.
        for shared in self.shared_experts:
            output = output + shared(tokens)  # (B, T, D)
        seq_aux_loss = self._compute_seq_aux_loss(routed["router_logits"], indices)  # ()
        seq_aux_loss = seq_aux_loss + self.router.compute_router_z_loss(routed["router_logits"])
        return {
            "output": output,
            "router_logits": routed["router_logits"],
            "expert_load": routed["expert_load"],
            "seq_aux_loss": seq_aux_loss,
        }
