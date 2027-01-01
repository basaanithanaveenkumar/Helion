"""DeepSeekMoE block with fine-grained routed experts and shared experts."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.moe.top_k_router import TopKRouter

_FP8_LINEAR_NAMES = ("Float8Linear", "MXLinear")
_FP8_ROW_ALIGN = 32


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
        # Runtime-only cross-loop route replay state (not parameters/buffers).
        self._replay_mode: str = "off"
        self._replay_scale: float = 1.0
        self._cached_route: tuple[Tensor, Tensor, Tensor, Tensor] | None = None

    def set_route_replay(self, mode: str, scale: float = 1.0) -> None:
        """Set cross-loop replay mode (``'off'``, ``'record'``, or ``'replay'``)."""
        if mode not in ("off", "record", "replay"):
            raise ValueError(f"route replay mode must be off/record/replay, got {mode!r}.")
        self._replay_mode = mode
        self._replay_scale = float(scale)
        if mode != "replay":
            self._cached_route = None

    def get_cached_route(self) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
        """Return detached loop-1 routing tuple for checkpoint recompute snapshots."""
        return self._cached_route

    def load_cached_route(
        self, route: tuple[Tensor, Tensor, Tensor, Tensor] | None
    ) -> None:
        """Load a snapshotted loop-1 routing tuple for replay execution."""
        self._cached_route = route

    def update_router_bias(self, load: Tensor, rate: float) -> None:
        """Delegate auxiliary-loss-free bias update to the internal ``TopKRouter``."""
        self.router.update_bias(load, rate)

    @staticmethod
    def _needs_fp8_pad(expert: nn.Module) -> bool:
        """Return True when ``expert`` contains an FP8/MXFP8 linear requiring 32-row alignment."""
        if isinstance(expert, SwiGLU):
            mods = (
                getattr(expert, "gate_up", None),
                getattr(expert, "gate", None),
                getattr(expert, "up", None),
                getattr(expert, "down", None),
            )
            return any(type(m).__name__ in _FP8_LINEAR_NAMES for m in mods if m is not None)
        return any(type(mod).__name__ in _FP8_LINEAR_NAMES for mod in expert.modules())

    @classmethod
    def _run_routed_expert(cls, expert: nn.Module, expert_in: Tensor) -> Tensor:
        """Pad dynamic routed token rows to a multiple of 32 for FP8/MXFP8 kernels."""
        num_tokens = expert_in.shape[0]
        pad = (-num_tokens) % _FP8_ROW_ALIGN
        if pad > 0 and cls._needs_fp8_pad(expert):
            padded = F.pad(expert_in, (0, 0, 0, pad))  # (M_pad, D)
            return expert(padded)[:num_tokens]  # (M, D)
        return expert(expert_in)  # (M, D)

    def _dispatch_routed(
        self, flat_tokens: Tensor, flat_indices: Tensor, flat_gates: Tensor
    ) -> Tensor:
        """Route tokens to experts with one sort and one bincount host sync."""
        flat_exp = flat_indices.reshape(-1)  # (N * K,)
        flat_w = flat_gates.reshape(-1)  # (N * K,)
        order = torch.argsort(flat_exp, stable=True)  # (N * K,)
        sorted_tok = torch.div(order, self.top_k, rounding_mode="floor")  # (N * K,)
        sorted_w = flat_w.index_select(0, order).unsqueeze(-1)  # (N * K, 1)
        sorted_in = flat_tokens.index_select(0, sorted_tok)  # (N * K, D)
        routed_out = torch.zeros_like(flat_tokens)  # (N, D)
        # Single host sync for all expert counts instead of one per expert.
        counts = torch.bincount(flat_exp, minlength=self.num_routed_experts).tolist()  # (E,)
        offset = 0
        for expert, count in zip(self.routed_experts, counts, strict=True):
            if count == 0:
                continue
            end = offset + count
            expert_in = sorted_in[offset:end]  # (M, D)
            expert_y = self._run_routed_expert(expert, expert_in)  # (M, D)
            expert_w = sorted_w[offset:end]  # (M, 1)
            weighted = (expert_y * expert_w).to(dtype=routed_out.dtype)  # (M, D)
            routed_out.index_add_(0, sorted_tok[offset:end], weighted)
            offset = end
        return routed_out  # (N, D)

    def _compute_seq_aux_loss(
        self, router_logits: Tensor, indices: Tensor, expert_load: Tensor | None = None
    ) -> Tensor:
        """Compute sequence-level auxiliary load-balance loss E * sum_i(f_i * P_i)."""
        probs = torch.softmax(router_logits.float(), dim=-1)  # (B, T, E)
        mean_prob = probs.mean(dim=(0, 1))  # (E,)
        if expert_load is not None:
            frac = expert_load.to(device=mean_prob.device, dtype=mean_prob.dtype)  # (E,)
        else:
            counts = torch.bincount(
                indices.reshape(-1), minlength=self.num_routed_experts
            ).to(dtype=mean_prob.dtype)  # (E,)
            frac = counts / counts.sum().clamp_min(1.0)  # (E,)
        return self.num_routed_experts * (frac * mean_prob).sum()  # ()

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        """Return ``{"output", "router_logits", "expert_load", "seq_aux_loss"}``."""
        # Step 1: route tokens or replay loop-1 expert assignments/weights.
        batch_size, seq_len, model_dim = tokens.shape
        replaying = self._replay_mode == "replay" and self._cached_route is not None
        if replaying:
            assert self._cached_route is not None
            gates, indices, router_logits, expert_load = self._cached_route
        else:
            routed = self.router(tokens)
            gates = routed["gates"]  # (B, T, K)
            indices = routed["indices"]  # (B, T, K)
            router_logits = routed["router_logits"]  # (B, T, E)
            expert_load = routed["expert_load"]  # (E,)
            if self._replay_mode == "record":
                self._cached_route = (
                    gates.detach(),
                    indices.detach(),
                    router_logits.detach(),
                    expert_load.detach(),
                )
        # Step 2: dispatch tokens to routed experts via single sort and bincount.
        flat_tokens = tokens.reshape(-1, model_dim)  # (N, D)
        flat_indices = indices.reshape(-1, self.top_k)  # (N, K)
        flat_gates = gates.reshape(-1, self.top_k)  # (N, K)
        routed_out = self._dispatch_routed(flat_tokens, flat_indices, flat_gates)  # (N, D)
        output = routed_out.view(batch_size, seq_len, model_dim)  # (B, T, D)
        # Step 3: add always-on shared expert outputs and compute sequence aux loss.
        for shared in self.shared_experts:
            output = output + shared(tokens)  # (B, T, D)
        if replaying:
            seq_aux_loss = tokens.new_zeros(())  # () already accounted for on loop 1
        else:
            seq_aux_loss = self._compute_seq_aux_loss(router_logits, indices, expert_load)  # ()
            seq_aux_loss = seq_aux_loss + self.router.compute_router_z_loss(router_logits)
            if self._replay_mode == "record":
                seq_aux_loss = seq_aux_loss * self._replay_scale  # () paper §3.4 scale by k
        return {
            "output": output,
            "router_logits": router_logits,
            "expert_load": expert_load,
            "seq_aux_loss": seq_aux_loss,
        }
