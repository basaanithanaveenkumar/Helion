"""Single DeepSeek-V3 sequential Multi-Token Prediction (MTP) Transformer stage."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@BLOCKS.register("deepseek_mtp_stage")
class DeepSeekMtpStage(nn.Module):
    """Fuses previous hidden state and shifted embedding through one causal Transformer block."""

    input_ports = (
        PortSpec("prev_hidden", ("B", "T", "D"), "floating"),
        PortSpec("shifted_embed", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    ffn_hidden_dim: int

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool = True, use_rope: bool = True, max_seq_len: int = 8192,
        rope_base: float = 10000.0, norm_eps: float = 1e-6, dropout: float = 0.0,
        use_bias: bool = False, flash_attention: str = "auto",
        use_fused_projections: bool = True, rope: RotaryEmbedding | None = None,
    ) -> None:
        """Validate dimensions and build norms, 2D->D fusion projection, GQA, and SwiGLU."""
        super().__init__()
        if min(model_dim, num_heads, num_kv_heads, ffn_hidden_dim, max_seq_len) <= 0:
            raise ValueError(
                "model_dim, num_heads, num_kv_heads, ffn_hidden_dim, and max_seq_len must be > 0."
            )
        if norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {norm_eps}.")
        self.model_dim = model_dim
        self.ffn_hidden_dim = ffn_hidden_dim
        self._build_sublayers(
            model_dim, num_heads, num_kv_heads, ffn_hidden_dim, use_qk_norm, use_rope,
            max_seq_len, rope_base, norm_eps, dropout, use_bias, flash_attention,
            use_fused_projections, rope,
        )

    def _build_sublayers(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        use_qk_norm: bool, use_rope: bool, max_seq_len: int, rope_base: float,
        norm_eps: float, dropout: float, use_bias: bool, flash_attention: str,
        use_fused_projections: bool, rope: RotaryEmbedding | None,
    ) -> None:
        """Construct RMSNorms, 2D->D projection, causal GQA, SwiGLU FFN, and output norm."""
        self.hidden_norm = RMSNorm(model_dim, eps=norm_eps)
        self.embed_norm = RMSNorm(model_dim, eps=norm_eps)
        self.proj = nn.Linear(2 * model_dim, model_dim, bias=use_bias)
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
        self.out_norm = RMSNorm(model_dim, eps=norm_eps)

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance to this stage's self-attention."""
        self.self_attn.rope = rope

    def fuse_inputs(self, prev_hidden: Tensor, shifted_embed: Tensor) -> Tensor:
        """Normalize ``prev_hidden`` and ``shifted_embed``, concatenate, and project ``2D -> D``."""
        # Step 1: normalize both streams before concatenation (DeepSeek-V3 Eq. 21).
        h_norm = self.hidden_norm(prev_hidden)  # (B, T, D)
        e_norm = self.embed_norm(shifted_embed)  # (B, T, D)
        # Step 2: concatenate along hidden dim and linearly project 2D -> D.
        fused = torch.cat([h_norm, e_norm], dim=-1)  # (B, T, 2D)
        return self.proj(fused)  # (B, T, D)

    def apply_block(self, tokens: Tensor) -> Tensor:
        """Apply one pre-RMSNorm causal GQA + SwiGLU Transformer block with residuals."""
        # Step 1: pre-norm causal self-attention residual sub-layer.
        normed_attn = self.attn_norm(tokens)  # (B, T, D)
        attn_out = self.self_attn(normed_attn)["output"]  # (B, T, D)
        hidden = tokens + attn_out  # (B, T, D)
        # Step 2: pre-norm SwiGLU FFN residual sub-layer.
        normed_ffn = self.ffn_norm(hidden)  # (B, T, D)
        ffn_out = self.ffn(normed_ffn)  # (B, T, D)
        return hidden + ffn_out  # (B, T, D)

    def forward(
        self, prev_hidden: Tensor, shifted_embed: Tensor, num_loops: int = 1,
        loop_embed: nn.Embedding | None = None, offset_vec: Tensor | None = None,
    ) -> Tensor:
        """Return refined hidden states ``(B, T, D)`` after ``num_loops`` block passes."""
        if isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 1:
            raise ValueError(f"num_loops must be an int >= 1 (not bool), got {num_loops!r}.")
        if prev_hidden.ndim != 3 or prev_hidden.shape != shifted_embed.shape:
            raise ValueError(
                f"Expected matching 3-D prev_hidden and shifted_embed, got "
                f"{tuple(prev_hidden.shape)} and {tuple(shifted_embed.shape)}."
            )
        # Step 1: fuse previous hidden state and shifted next-token embedding.
        anchor = self.fuse_inputs(prev_hidden, shifted_embed)  # (B, T, D)
        # Step 2: optionally add per-offset conditioning vector.
        base = anchor + offset_vec if offset_vec is not None else anchor  # (B, T, D)
        # Step 3: apply the Transformer block num_loops times with anchor blending on loop > 0.
        state: Tensor | None = None
        for loop_idx in range(num_loops):
            step_in = base if loop_idx == 0 else 0.5 * (state + base)  # type: ignore[operator]
            if loop_embed is not None:
                step_vec = loop_embed.weight[loop_idx].view(1, 1, -1)  # (1, 1, D)
                step_in = step_in + step_vec  # (B, T, D)
            state = self.apply_block(step_in)  # (B, T, D)
        assert state is not None
        # Step 4: normalize stage output before chaining or scoring.
        return self.out_norm(state)  # (B, T, D)
