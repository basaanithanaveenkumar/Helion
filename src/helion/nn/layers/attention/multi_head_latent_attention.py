"""Multi-Head Latent Attention (MLA) layer with decoupled RoPE."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.attention.attention_base import AttentionBase
from helion.nn.layers.attention.flash_attention_dispatch import FlashAttentionDispatch
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@LAYERS.register("multi_head_latent_attention")
class MultiHeadLatentAttention(AttentionBase):
    """DeepSeek-V2/V3 style attention with low-rank KV compression and decoupled RoPE."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("weights", ("B", "H", "T", "T"), "floating", optional=True),
        PortSpec("kv_latent", ("B", "T", "R"), "floating"),
        PortSpec("query", ("B", "H", "T", "d_qk"), "floating"),
        PortSpec("key", ("B", "H", "T", "d_qk"), "floating"),
        PortSpec("value", ("B", "H", "T", "d_v"), "floating"),
    )

    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    q_lora_rank: int | None
    use_bias: bool
    max_seq_len: int
    rope_base: float

    def __init__(
        self, model_dim: int, num_heads: int, kv_lora_rank: int, qk_nope_head_dim: int,
        qk_rope_head_dim: int, v_head_dim: int, q_lora_rank: int | None = None,
        dropout: float = 0.0, is_causal: bool = True, use_bias: bool = False,
        max_seq_len: int = 2048, rope_base: float = 10000.0,
        rope: RotaryEmbedding | None = None, use_qk_norm: bool = False,
        use_output_gate: bool = False, flash_attention: str | bool = "auto",
    ) -> None:
        """Initialize low-rank KV/Q projections, norms, optional RoPE, and sigmoid gate."""
        super().__init__(model_dim, num_heads, dropout=dropout, is_causal=is_causal)
        self._validate_dims(kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim)
        if q_lora_rank is not None and q_lora_rank <= 0:
            raise ValueError(f"q_lora_rank must be positive or None, got {q_lora_rank}.")
        self.kv_lora_rank, self.qk_nope_head_dim = kv_lora_rank, qk_nope_head_dim
        self.qk_rope_head_dim, self.v_head_dim = qk_rope_head_dim, v_head_dim
        self.q_lora_rank, self.use_bias = q_lora_rank, use_bias
        self.max_seq_len, self.rope_base = max_seq_len, rope_base
        self.use_qk_norm, self.use_output_gate = use_qk_norm, use_output_gate
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self._init_projections(model_dim, num_heads, use_bias)
        self.rope: RotaryEmbedding | None = (
            (rope if rope is not None else RotaryEmbedding(qk_rope_head_dim, max_seq_len, rope_base))  # noqa: E501
            if qk_rope_head_dim > 0 else None
        )
        self.fa_dispatch = FlashAttentionDispatch(mode=flash_attention, layer_name="mla")

    def _validate_dims(
        self, kv_lora_rank: int, qk_nope_head_dim: int, qk_rope_head_dim: int, v_head_dim: int,
    ) -> None:
        """Validate MLA dimensions (allowing ``qk_rope_head_dim=0`` for pure NoPE)."""
        for name, val in (("kv_lora_rank", kv_lora_rank), ("qk_nope_head_dim", qk_nope_head_dim),
                          ("v_head_dim", v_head_dim)):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}.")
        if qk_rope_head_dim < 0 or qk_rope_head_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be non-negative even, got {qk_rope_head_dim}.")  # noqa: E501

    def _init_projections(self, model_dim: int, num_heads: int, use_bias: bool) -> None:
        """Create Q, KV low-rank projections, RMSNorm layers, optional gate, and output head."""
        if self.q_lora_rank is None:
            self.q_down_projection: nn.Linear | None = None
            self.q_norm: nn.RMSNorm | None = None
            self.q_projection = nn.Linear(model_dim, num_heads * self.qk_head_dim, bias=use_bias)
        else:
            self.q_down_projection = nn.Linear(model_dim, self.q_lora_rank, bias=use_bias)
            self.q_norm = nn.RMSNorm(self.q_lora_rank)
            self.q_projection = nn.Linear(self.q_lora_rank, num_heads * self.qk_head_dim, bias=use_bias)  # noqa: E501
        self.q_head_norm: nn.RMSNorm | None = nn.RMSNorm(self.qk_head_dim) if self.use_qk_norm else None  # noqa: E501
        self.k_rope_norm: nn.RMSNorm | None = (
            nn.RMSNorm(self.qk_rope_head_dim) if (self.use_qk_norm and self.qk_rope_head_dim > 0) else None  # noqa: E501
        )
        kv_down_dim = self.kv_lora_rank + self.qk_rope_head_dim
        kv_up_dim = num_heads * (self.qk_nope_head_dim + self.v_head_dim)
        self.kv_down_projection = nn.Linear(model_dim, kv_down_dim, bias=use_bias)
        self.kv_norm = nn.RMSNorm(self.kv_lora_rank)
        self.kv_up_projection = nn.Linear(self.kv_lora_rank, kv_up_dim, bias=use_bias)
        out_in = num_heads * self.v_head_dim
        self.output_gate: nn.Linear | None = (
            nn.Linear(model_dim, out_in, bias=use_bias) if self.use_output_gate else None
        )
        self.output_projection = nn.Linear(out_in, model_dim, bias=use_bias)

    def _project_query(self, tokens: Tensor) -> Tensor:
        """Project tokens to decoupled RoPE queries of shape ``(B, H, T, d_nope + d_rope)``."""
        if self.q_down_projection is not None and self.q_norm is not None:
            q_raw = self.q_projection(self.q_norm(self.q_down_projection(tokens)))  # (B,T,H*d_qk)
        else:
            q_raw = self.q_projection(tokens)  # (B, T, H * qk_head_dim)
        q_heads = self._split_heads(q_raw, self.num_heads, self.qk_head_dim)  # (B, H, T, d_qk)
        if self.q_head_norm is not None:
            q_heads = self.q_head_norm(q_heads)  # (B, H, T, d_qk) per-head Q-RMSNorm
        if self.rope is None:
            return q_heads  # (B, H, T, d_nope) pure NoPE
        q_nope, q_rope = torch.split(q_heads, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)  # noqa: E501
        return torch.cat([q_nope, self.rope(q_rope)], dim=-1)  # (B, H, T, d_nope + d_rope)

    def _project_kv(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project tokens to normalized ``kv_latent``, ``key``, and ``value`` tensors."""
        kv_raw = self.kv_down_projection(tokens)  # (B, T, kv_lora_rank + d_rope)
        kv_latent, k_rope_raw = torch.split(kv_raw, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)  # noqa: E501
        kv_latent = self.kv_norm(kv_latent)  # (B, T, kv_lora_rank)
        kv_up = self.kv_up_projection(kv_latent)  # (B, T, H * (d_nope + d_v))
        kv_heads = self._split_heads(kv_up, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)  # noqa: E501
        k_nope, value = torch.split(kv_heads, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        if self.rope is None:
            return kv_latent, k_nope, value
        if self.k_rope_norm is not None:
            k_rope_raw = self.k_rope_norm(k_rope_raw)  # (B, T, d_rope) RMSNorm on k^R
        k_rope = self.rope(k_rope_raw.unsqueeze(1)).expand(-1, self.num_heads, -1, -1)  # (B,H,T,d)
        return kv_latent, torch.cat([k_nope, k_rope], dim=-1), value

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run multi-head latent attention on ``tokens`` of shape ``(B, T, model_dim)``."""
        # Step 1: validate input tokens and extract dimensions.
        self._validate_tokens(tokens)
        batch_size, seq_len, _ = tokens.shape
        # Step 2: compute decoupled RoPE query and compressed KV tensors.
        query = self._project_query(tokens)  # (B, H, T, d_nope + d_rope)
        kv_latent, key, value = self._project_kv(tokens)  # (B,T,r), (B,H,T,d_qk), (B,H,T,d_v)
        # Step 3: run fused FA4/FA2/SDPA on CUDA when no external mask is requested.
        use_fast = (
            query.is_cuda and attention_mask is None and self.fa_dispatch.mode != "off"
        )
        if use_fast:
            drop_p = self.dropout if self.training else 0.0
            attended = self.fa_dispatch.forward(
                query, key, value, is_causal=self.is_causal, dropout_p=drop_p
            )  # (B, H, T, d_v)
            weights = query.new_empty(0)  # placeholder; fused kernel does not materialize (B,H,T,T)
        else:
            causal_mask = (
                self._build_causal_mask(seq_len, tokens.device, tokens.dtype)
                if self.is_causal
                else None
            )  # (1, 1, T, T) or None
            user_mask = self._prepare_mask(
                attention_mask, batch_size, seq_len, tokens.device, tokens.dtype
            )  # (B, H, T, T) or None
            combined_mask = self._combine_masks(causal_mask, user_mask)  # (B, H, T, T) or None
            scale = 1.0 / math.sqrt(self.qk_head_dim)
            attended, weights = self._compute_attention(query, key, value, scale, mask=combined_mask)  # noqa: E501
        # Step 4: merge heads, apply optional sigmoid gate, and project output.
        merged = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)  # (B,T,H*d_v)
        if self.output_gate is not None:
            merged = merged * torch.sigmoid(self.output_gate(tokens))  # (B, T, H*d_v) sigmoid gate
        output = self.output_projection(merged)  # (B, T, model_dim)
        return {
            "output": output, "weights": weights, "kv_latent": kv_latent,
            "query": query, "key": key, "value": value,
        }
