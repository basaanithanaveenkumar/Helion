"""Single DeepSeek-V3 MTP Transformer decoder layer with optional ELR conditioning."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _is_positive_int(value: object) -> bool:
    """Return True when ``value`` is a non-bool integer strictly greater than zero."""
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _is_nonneg_int(value: object) -> bool:
    """Return True when ``value`` is a non-bool integer greater than or equal to zero."""
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


@BLOCKS.register("deepseek_mtp_layer")
class DeepSeekMtpLayer(nn.Module):
    """One pre-RMSNorm causal GQA + SwiGLU/MoE layer with optional ``LoopConditionedSublayer``s."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating", optional=True),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    ffn_hidden_dim: int
    use_elr_cond: bool
    use_moe: bool
    attn_norm: RMSNorm
    self_attn: GroupedQueryAttention
    ffn_norm: RMSNorm
    ffn: SwiGLU | DeepSeekMoE
    attn_cond: LoopConditionedSublayer | None
    ffn_cond: LoopConditionedSublayer | None
    last_expert_load: Tensor | None
    last_seq_aux_loss: Tensor | None

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool = True, use_rope: bool = True, max_seq_len: int = 8192,
        rope_base: float = 10000.0, norm_eps: float = 1e-6, dropout: float = 0.0,
        use_bias: bool = False, flash_attention: str = "auto",
        use_fused_projections: bool = True, rope: RotaryEmbedding | None = None,
        use_elr_cond: bool = False, d_cond: int = 256, low_rank: int = 256,
        use_moe: bool = False, num_routed_experts: int = 8, num_shared_experts: int = 1,
        top_k: int = 2, expert_hidden_dim: int = 1024, moe_max_loops: int = 1,
    ) -> None:
        """Validate dimensions and build causal GQA, SwiGLU/MoE, norms, and ELR wrappers."""
        super().__init__()
        for dim_name, dim_val in (
            ("model_dim", model_dim), ("num_heads", num_heads), ("num_kv_heads", num_kv_heads),
            ("ffn_hidden_dim", ffn_hidden_dim), ("max_seq_len", max_seq_len),
        ):
            if not _is_positive_int(dim_val):
                raise ValueError(f"{dim_name} must be a positive int (not bool), got {dim_val!r}.")
        if norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {norm_eps}.")
        if use_elr_cond and (not _is_positive_int(d_cond) or not _is_positive_int(low_rank)):
            raise ValueError(
                f"d_cond and low_rank must be positive ints when use_elr_cond=True, "
                f"got d_cond={d_cond!r}, low_rank={low_rank!r}."
            )
        if use_moe:
            for name, val in (
                ("num_routed_experts", num_routed_experts), ("top_k", top_k),
                ("expert_hidden_dim", expert_hidden_dim), ("moe_max_loops", moe_max_loops),
            ):
                if not _is_positive_int(val):
                    raise ValueError(f"{name} must be a positive int (not bool), got {val!r}.")
            if not _is_nonneg_int(num_shared_experts):
                raise ValueError(
                    f"num_shared_experts must be int >= 0 (not bool), got {num_shared_experts!r}."
                )
            if top_k > num_routed_experts:
                raise ValueError(
                    f"top_k ({top_k}) must be <= num_routed_experts ({num_routed_experts})."
                )
        self.model_dim, self.ffn_hidden_dim = model_dim, ffn_hidden_dim
        self.use_elr_cond, self.use_moe = bool(use_elr_cond), bool(use_moe)
        self.last_expert_load, self.last_seq_aux_loss = None, None
        self._build_sublayers(
            model_dim, num_heads, num_kv_heads, ffn_hidden_dim, use_qk_norm, use_rope,
            max_seq_len, rope_base, norm_eps, dropout, use_bias, flash_attention,
            use_fused_projections, rope, d_cond, low_rank,
            num_routed_experts, num_shared_experts, top_k, expert_hidden_dim, moe_max_loops,
        )

    def _build_sublayers(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool, use_rope: bool, max_seq_len: int, rope_base: float,
        norm_eps: float, dropout: float, use_bias: bool, flash_attention: str,
        use_fused_projections: bool, rope: RotaryEmbedding | None, d_cond: int, low_rank: int,
        num_routed_experts: int, num_shared_experts: int, top_k: int,
        expert_hidden_dim: int, moe_max_loops: int,
    ) -> None:
        """Construct RMSNorms, causal GQA, SwiGLU/MoE FFN, and optional ELR sublayer wrappers."""
        self.attn_norm = RMSNorm(model_dim, eps=norm_eps)
        self.self_attn = GroupedQueryAttention(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            dropout=dropout, is_causal=True, use_bias=use_bias, use_qk_norm=use_qk_norm,
            use_rope=use_rope, max_seq_len=max_seq_len, rope_base=rope_base, rope=rope,
            flash_attention=flash_attention, use_fused_projections=use_fused_projections,
        )
        self.ffn_norm = RMSNorm(model_dim, eps=norm_eps)
        if self.use_moe:
            self.ffn = DeepSeekMoE(
                model_dim=model_dim, expert_hidden_dim=expert_hidden_dim,
                num_routed_experts=num_routed_experts, top_k=top_k,
                num_shared_experts=num_shared_experts, use_bias=use_bias, dropout=dropout,
                router_scoring="sigmoid", router_balancing="bias",
                routed_scaling_factor=1.0, max_loops=moe_max_loops,
            )
        else:
            self.ffn = SwiGLU(
                model_dim=model_dim, hidden_dim=ffn_hidden_dim, use_bias=use_bias,
                dropout=dropout, use_fused_projections=use_fused_projections,
            )
        if self.use_elr_cond:
            self.attn_cond = LoopConditionedSublayer(model_dim, d_cond=d_cond, rank=low_rank)
            self.ffn_cond = LoopConditionedSublayer(model_dim, d_cond=d_cond, rank=low_rank)
        else:
            self.attn_cond, self.ffn_cond = None, None

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance to this layer's self-attention."""
        self.self_attn.rope = rope

    def _run_attn(self, tokens: Tensor) -> Tensor:
        """Run causal self-attention and return the projected output tensor."""
        return self.self_attn(tokens)["output"]  # (B, T, D)

    def _run_ffn(self, tokens: Tensor) -> Tensor:
        """Run dense SwiGLU or sparse DeepSeekMoE, caching detached load and aux loss."""
        if not self.use_moe:
            return self.ffn(tokens)  # (B, T, D)
        out = self.ffn(tokens)
        self.last_expert_load = out["expert_load"].detach()  # (E,)
        self.last_seq_aux_loss = out["seq_aux_loss"]  # ()
        return out["output"]  # (B, T, D)

    def forward(self, tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        """Apply pre-norm causal GQA + SwiGLU/MoE (ELR-conditioned when ``use_elr_cond=True``)."""
        # Step 1: require conditioning vector when ELR sublayer wrappers are enabled.
        if self.use_elr_cond and cond is None:
            raise ValueError("cond must be provided when use_elr_cond=True.")
        # Step 2: causal self-attention residual sub-layer.
        if self.attn_cond is not None:
            assert cond is not None
            hidden = self.attn_cond(tokens, cond, self.attn_norm, self._run_attn)  # (B, T, D)
        else:
            normed_attn = self.attn_norm(tokens)  # (B, T, D)
            attn_out = self._run_attn(normed_attn)  # (B, T, D)
            hidden = tokens + attn_out  # (B, T, D)
        # Step 3: SwiGLU/MoE FFN residual sub-layer.
        if self.ffn_cond is not None:
            assert cond is not None
            return self.ffn_cond(hidden, cond, self.ffn_norm, self._run_ffn)  # (B, T, D)
        normed_ffn = self.ffn_norm(hidden)  # (B, T, D)
        ffn_out = self._run_ffn(normed_ffn)  # (B, T, D)
        return hidden + ffn_out  # (B, T, D)
