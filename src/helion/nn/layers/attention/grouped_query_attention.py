"""Grouped-Query Attention (GQA) layer."""

import math

import torch.nn as nn
from torch import Tensor

from helion.core.registry import LAYERS
from helion.nn.layers.attention.attention_base import AttentionBase


@LAYERS.register("grouped_query_attention")
class GroupedQueryAttention(AttentionBase):
    """Multi-head attention sharing key/value heads across query head groups.

    Matches multi-head attention (MHA) when ``num_kv_heads == num_heads`` and
    multi-query attention (MQA) when ``num_kv_heads == 1``.
    """

    num_kv_heads: int
    head_dim: int
    group_size: int
    use_bias: bool

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        is_causal: bool = True,
        use_bias: bool = False,
    ) -> None:
        """Initialize Q, K, V, and output projections for GQA."""
        super().__init__(
            model_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            is_causal=is_causal,
        )
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}.")
        if model_dim % num_heads != 0:
            raise ValueError(
                f"model_dim ({model_dim}) must be divisible by num_heads ({num_heads})."
            )
        if num_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
            )
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads
        self.group_size = num_heads // num_kv_heads
        self.use_bias = use_bias
        kv_dim = num_kv_heads * self.head_dim
        self.query_projection = nn.Linear(model_dim, model_dim, bias=use_bias)
        self.key_projection = nn.Linear(model_dim, kv_dim, bias=use_bias)
        self.value_projection = nn.Linear(model_dim, kv_dim, bias=use_bias)
        self.output_projection = nn.Linear(model_dim, model_dim, bias=use_bias)

    def _project_qkv(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project tokens to query and repeated key/value heads."""
        q_raw = self.query_projection(tokens)  # (B, T, D)
        k_raw = self.key_projection(tokens)  # (B, T, H_kv * d)
        v_raw = self.value_projection(tokens)  # (B, T, H_kv * d)
        query = self._split_heads(q_raw, self.num_heads, self.head_dim)  # (B, H_q, T, d)
        key = self._split_heads(k_raw, self.num_kv_heads, self.head_dim)  # (B, H_kv, T, d)
        value = self._split_heads(v_raw, self.num_kv_heads, self.head_dim)  # (B, H_kv, T, d)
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
        # Step 2: project tokens into query and repeated key/value heads.
        query, key, value = self._project_qkv(tokens)  # (B, H_q, T, d)
        # Step 3: build causal and optional user masks.
        causal_mask = (
            self._build_causal_mask(seq_len, tokens.device, tokens.dtype)
            if self.is_causal
            else None
        )  # (1, 1, T, T) or None
        user_mask = self._prepare_mask(
            attention_mask, batch_size, seq_len, tokens.device, tokens.dtype
        )  # broadcastable (B, H, T, T) or None
        combined_mask = self._combine_masks(causal_mask, user_mask)
        # Step 4: compute scaled dot-product attention and project output.
        scale = 1.0 / math.sqrt(self.head_dim)
        attended, weights = self._compute_attention(
            query, key, value, scale, mask=combined_mask
        )  # (B, H_q, T, d), (B, H_q, T, T)
        merged = (
            attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.model_dim)
        )  # (B, T, D)
        output = self.output_projection(merged)  # (B, T, model_dim)
        return {"output": output, "weights": weights, "query": query, "key": key, "value": value}
