"""Sliding Window Attention (SWA) layer with grouped-query head support."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.attention.attention_base import AttentionBase


@LAYERS.register("sliding_window_attention")
class SlidingWindowAttention(AttentionBase):
    """GQA-capable attention restricted to a local window of ``window_size`` tokens.

    When ``is_causal=True``, query ``i`` attends to ``i - window_size + 1 <= j <= i``.
    When ``is_causal=False``, query ``i`` attends to ``|i - j| < window_size``.
    Matches ``GroupedQueryAttention`` when ``window_size >= T`` with identical weights.
    """

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("weights", ("B", "H", "T", "T"), "floating"),
        PortSpec("query", ("B", "H", "T", "d"), "floating"),
        PortSpec("key", ("B", "H", "T", "d"), "floating"),
        PortSpec("value", ("B", "H", "T", "d"), "floating"),
    )

    num_kv_heads: int
    head_dim: int
    group_size: int
    window_size: int
    use_bias: bool

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        window_size: int,
        dropout: float = 0.0,
        is_causal: bool = True,
        use_bias: bool = False,
    ) -> None:
        """Initialize Q, K, V, and output projections for sliding-window attention."""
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
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")
        self.num_kv_heads = num_kv_heads
        self.head_dim = model_dim // num_heads
        self.group_size = num_heads // num_kv_heads
        self.window_size = window_size
        self.use_bias = use_bias
        kv_dim = num_kv_heads * self.head_dim
        self.query_projection = nn.Linear(model_dim, model_dim, bias=use_bias)
        self.key_projection = nn.Linear(model_dim, kv_dim, bias=use_bias)
        self.value_projection = nn.Linear(model_dim, kv_dim, bias=use_bias)
        self.output_projection = nn.Linear(model_dim, model_dim, bias=use_bias)

    def _build_window_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build additive sliding-window mask of shape ``(1, 1, T, T)``."""
        positions = torch.arange(seq_len, device=device)  # (T,)
        distance = positions[:, None] - positions[None, :]  # (T, T): i - j
        if self.is_causal:
            allowed = (distance >= 0) & (distance < self.window_size)  # (T, T)
        else:
            allowed = distance.abs() < self.window_size  # (T, T)
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)  # (T, T)
        return mask.masked_fill(~allowed, float("-inf"))[None, None, :, :]  # (1, 1, T, T)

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
        """Run sliding-window attention on ``tokens`` of shape ``(B, T, model_dim)``."""
        # Step 1: validate input tokens and extract dimensions.
        self._validate_tokens(tokens)
        batch_size, seq_len, _ = tokens.shape
        # Step 2: project tokens into query and repeated key/value heads.
        query, key, value = self._project_qkv(tokens)  # (B, H_q, T, d)
        # Step 3: build sliding-window mask and combine with optional user mask.
        window_mask = self._build_window_mask(seq_len, tokens.device, tokens.dtype)  # (1, 1, T, T)
        user_mask = self._prepare_mask(
            attention_mask, batch_size, seq_len, tokens.device, tokens.dtype
        )  # broadcastable (B, H, T, T) or None
        combined_mask = self._combine_masks(window_mask, user_mask)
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
