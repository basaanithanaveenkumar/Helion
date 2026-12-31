"""Single DeepSeek-V3 MTP Transformer decoder layer with optional ELR conditioning."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _is_positive_int(value: object) -> bool:
    """Return True when ``value`` is a non-bool integer strictly greater than zero."""
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


@BLOCKS.register("deepseek_mtp_layer")
class DeepSeekMtpLayer(nn.Module):
    """One pre-RMSNorm causal GQA + SwiGLU layer with optional ``LoopConditionedSublayer``s."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating", optional=True),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    ffn_hidden_dim: int
    use_elr_cond: bool
    attn_norm: RMSNorm
    self_attn: GroupedQueryAttention
    ffn_norm: RMSNorm
    ffn: SwiGLU
    attn_cond: LoopConditionedSublayer | None
    ffn_cond: LoopConditionedSublayer | None

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool = True, use_rope: bool = True, max_seq_len: int = 8192,
        rope_base: float = 10000.0, norm_eps: float = 1e-6, dropout: float = 0.0,
        use_bias: bool = False, flash_attention: str = "auto",
        use_fused_projections: bool = True, rope: RotaryEmbedding | None = None,
        use_elr_cond: bool = False, d_cond: int = 256, low_rank: int = 256,
    ) -> None:
        """Validate dimensions and build causal GQA, SwiGLU, norms, and optional ELR wrappers."""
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
        self.model_dim, self.ffn_hidden_dim = model_dim, ffn_hidden_dim
        self.use_elr_cond = bool(use_elr_cond)
        self._build_sublayers(
            model_dim, num_heads, num_kv_heads, ffn_hidden_dim, use_qk_norm, use_rope,
            max_seq_len, rope_base, norm_eps, dropout, use_bias, flash_attention,
            use_fused_projections, rope, d_cond, low_rank,
        )

    def _build_sublayers(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool, use_rope: bool, max_seq_len: int, rope_base: float,
        norm_eps: float, dropout: float, use_bias: bool, flash_attention: str,
        use_fused_projections: bool, rope: RotaryEmbedding | None, d_cond: int, low_rank: int,
    ) -> None:
        """Construct RMSNorms, causal GQA, SwiGLU FFN, and optional ELR sublayer wrappers."""
        self.attn_norm = RMSNorm(model_dim, eps=norm_eps)
        self.self_attn = GroupedQueryAttention(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            dropout=dropout, is_causal=True, use_bias=use_bias, use_qk_norm=use_qk_norm,
            use_rope=use_rope, max_seq_len=max_seq_len, rope_base=rope_base, rope=rope,
            flash_attention=flash_attention, use_fused_projections=use_fused_projections,
        )
        self.ffn_norm = RMSNorm(model_dim, eps=norm_eps)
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

    def forward(self, tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        """Apply pre-norm causal GQA + SwiGLU (ELR-conditioned when ``use_elr_cond=True``)."""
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
        # Step 3: SwiGLU FFN residual sub-layer.
        if self.ffn_cond is not None:
            assert cond is not None
            return self.ffn_cond(hidden, cond, self.ffn_norm, self.ffn)  # (B, T, D)
        normed_ffn = self.ffn_norm(hidden)  # (B, T, D)
        ffn_out = self.ffn(normed_ffn)  # (B, T, D)
        return hidden + ffn_out  # (B, T, D)
