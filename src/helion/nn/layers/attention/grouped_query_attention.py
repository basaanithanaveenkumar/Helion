"""Grouped-Query Attention (GQA) layer with optional QK-Norm, RoPE, and logit soft-capping."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.kv_cache_context import get_active_kv_cache
from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.attention.attention_base import AttentionBase
from helion.nn.layers.attention.flash_attention_dispatch import FlashAttentionDispatch
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@LAYERS.register("grouped_query_attention")
class GroupedQueryAttention(AttentionBase):
    """Multi-head attention sharing key/value heads across query head groups.

    Matches multi-head attention (MHA) when ``num_kv_heads == num_heads`` and
    multi-query attention (MQA) when ``num_kv_heads == 1``.
    """

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("weights", ("B", "H", "T", "T"), "floating", optional=True),
        PortSpec("query", ("B", "H", "T", "d"), "floating"),
        PortSpec("key", ("B", "H_kv", "T", "d"), "floating"),
        PortSpec("value", ("B", "H_kv", "T", "d"), "floating"),
        PortSpec("attention_logit_max", (), "floating"),
    )

    num_kv_heads: int
    head_dim: int
    kv_dim: int
    group_size: int
    use_bias: bool
    use_qk_norm: bool
    use_rope: bool
    logit_softcap: float | None
    use_fused_projections: bool

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        is_causal: bool = True,
        use_bias: bool = False,
        use_qk_norm: bool = False,
        use_rope: bool = False,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        logit_softcap: float | None = None,
        rope: RotaryEmbedding | None = None,
        flash_attention: str | bool = "auto",
        use_output_gate: bool = False,
        use_fused_projections: bool = False,
    ) -> None:
        """Initialize Q, K, V, output projections, and optional QK-Norm / shared RoPE."""
        super().__init__(
            model_dim=model_dim, num_heads=num_heads, dropout=dropout, is_causal=is_causal
        )
        self._validate_gqa_args(model_dim, num_heads, num_kv_heads, logit_softcap)
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.group_size = num_heads // num_kv_heads
        self.use_bias = use_bias
        self.use_qk_norm = use_qk_norm
        self.use_rope = use_rope
        self.logit_softcap = logit_softcap
        self.use_fused_projections = use_fused_projections
        if use_fused_projections:
            # Fuse Q, K, V into one GEMM [D -> D + 2*kv_dim] (exact math, fewer launches).
            self.qkv_projection = nn.Linear(model_dim, model_dim + 2 * self.kv_dim, bias=use_bias)
        else:
            self.query_projection = nn.Linear(model_dim, model_dim, bias=use_bias)
            self.key_projection = nn.Linear(model_dim, self.kv_dim, bias=use_bias)
            self.value_projection = nn.Linear(model_dim, self.kv_dim, bias=use_bias)
        self.output_projection = nn.Linear(model_dim, model_dim, bias=use_bias)
        self.q_norm: RMSNorm | None = RMSNorm(self.head_dim) if use_qk_norm else None
        self.k_norm: RMSNorm | None = RMSNorm(self.head_dim) if use_qk_norm else None
        default_rope = (
            RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)
            if (use_rope and rope is None) else None
        )
        self.rope: RotaryEmbedding | None = (rope or default_rope) if use_rope else None
        self.fa_dispatch = FlashAttentionDispatch(mode=flash_attention, layer_name="gqa")
        self.output_gate: nn.Linear | None = (
            nn.Linear(model_dim, model_dim, bias=use_bias) if use_output_gate else None
        )

    def _validate_gqa_args(
        self,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        logit_softcap: float | None,
    ) -> None:
        """Validate head counts, divisibility, and optional soft-cap."""
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}.")
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim ({model_dim}) not divisible by num_heads ({num_heads}).")
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads})."
            )
        if logit_softcap is not None and logit_softcap <= 0.0:
            raise ValueError(f"logit_softcap must be positive or None, got {logit_softcap}.")

    def _project_qkv_raw(
        self, tokens: Tensor, position_offset: int = 0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project tokens to query and un-repeated key/value heads with optional QK-Norm/RoPE."""
        if self.use_fused_projections:
            qkv = self.qkv_projection(tokens)  # (B, T, D + 2*kv_dim)
            q_raw, k_raw, v_raw = qkv.split((self.model_dim, self.kv_dim, self.kv_dim), dim=-1)
        else:
            q_raw = self.query_projection(tokens)  # (B, T, D)
            k_raw = self.key_projection(tokens)  # (B, T, kv_dim)
            v_raw = self.value_projection(tokens)  # (B, T, kv_dim)
        query = self._split_heads(q_raw, self.num_heads, self.head_dim)  # (B, H_q, T, d)
        key = self._split_heads(k_raw, self.num_kv_heads, self.head_dim)  # (B, H_kv, T, d)
        value = self._split_heads(v_raw, self.num_kv_heads, self.head_dim)  # (B, H_kv, T, d)
        if self.q_norm is not None and self.k_norm is not None:
            query = self.q_norm(query)  # (B, H_q, T, d) QK-Norm
            key = self.k_norm(key)  # (B, H_kv, T, d) QK-Norm
        if self.rope is not None:
            query = self.rope(query, position_offset=position_offset)  # (B, H_q, T, d) RoPE
            key = self.rope(key, position_offset=position_offset)  # (B, H_kv, T, d) RoPE
        return query, key, value

    def _project_qkv(
        self, tokens: Tensor, position_offset: int = 0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project tokens to query/key/value heads with optional QK-Norm and RoPE."""
        query, key, value = self._project_qkv_raw(tokens, position_offset=position_offset)
        key = key.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
        value = value.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
        return query, key, value

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run grouped-query attention on ``tokens`` of shape ``(B, T, model_dim)``."""
        # Step 1: validate input tokens and extract dimensions.
        self._validate_tokens(tokens)
        batch_size, seq_len, _ = tokens.shape
        kv_cache = get_active_kv_cache()
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        # Step 2: project tokens into query and compact key/value heads (avoid K/V copy for GQA).
        query, key_kv, value_kv = self._project_qkv_raw(tokens, position_offset=pos_offset)
        # Step 3: attend over cached or current K/V (native GQA on CUDA Flash/SDPA paths).
        if kv_cache is not None:
            full_k_kv, full_v_kv = kv_cache.update(id(self), key_kv, value_kv, window_size=None)
            if seq_len == 1 and attention_mask is None and self.logit_softcap is None:
                attended = FlashAttentionDispatch.sdpa_attention(
                    query, full_k_kv, full_v_kv, attn_mask=None, dropout_p=0.0, is_causal=False
                )  # (B, H_q, 1, d)
                weights, logit_max = query.new_empty(0), query.new_zeros(())
            else:
                attn_k = full_k_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T_kv, d)
                attn_v = full_v_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T_kv, d)
                off_mask = self._build_offset_mask(
                    seq_len, attn_k.shape[2], tokens.device, tokens.dtype
                )
                user_mask = self._prepare_mask(
                    attention_mask, batch_size, attn_k.shape[2], tokens.device, tokens.dtype
                )
                combined = self._combine_masks(off_mask, user_mask)
                scale = 1.0 / math.sqrt(self.head_dim)
                attended, weights, logit_max = self._compute_attention_with_stats(
                    query, attn_k, attn_v, scale, mask=combined, logit_softcap=self.logit_softcap
                )
                if attn_k.shape[2] != seq_len:
                    weights = query.new_empty(0)
        elif (
            query.is_cuda
            and attention_mask is None
            and self.logit_softcap is None
            and self.fa_dispatch.mode != "off"
        ):
            drop_p = self.dropout if self.training else 0.0
            attended = self.fa_dispatch.forward(
                query, key_kv, value_kv, is_causal=self.is_causal, dropout_p=drop_p
            )  # (B, H_q, T, d) native GQA without repeating K/V
            weights = query.new_empty(0)  # placeholder; fused kernel does not materialize (B,H,T,T)
            logit_max = query.new_zeros(())  # ()
        else:
            key = key_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
            value = value_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
            causal_mask = (
                self._build_causal_mask(seq_len, tokens.device, tokens.dtype)
                if self.is_causal
                else None
            )  # (1, 1, T, T) or None
            user_mask = self._prepare_mask(
                attention_mask, batch_size, seq_len, tokens.device, tokens.dtype
            )  # broadcastable (B, H, T, T) or None
            combined_mask = self._combine_masks(causal_mask, user_mask)
            scale = 1.0 / math.sqrt(self.head_dim)
            attended, weights, logit_max = self._compute_attention_with_stats(
                query, key, value, scale, mask=combined_mask, logit_softcap=self.logit_softcap
            )  # (B, H_q, T, d), (B, H_q, T, T), ()
        # Step 4: merge heads, apply optional sigmoid gate, and project output.
        merged = (
            attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.model_dim)
        )  # (B, T, D)
        if self.output_gate is not None:
            merged = merged * torch.sigmoid(self.output_gate(tokens))  # (B, T, D) sigmoid gate
        output = self.output_projection(merged)  # (B, T, model_dim)
        return {
            "output": output,
            "weights": weights,
            "query": query,
            "key": key_kv,
            "value": value_kv,
            "attention_logit_max": logit_max,
        }
