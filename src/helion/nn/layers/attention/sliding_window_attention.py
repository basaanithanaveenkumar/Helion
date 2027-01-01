"""Sliding Window Attention (SWA) layer with grouped-query head support."""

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


@LAYERS.register("sliding_window_attention")
class SlidingWindowAttention(AttentionBase):
    """GQA-capable local window attention with optional QK-Norm, RoPE, and sigmoid gate.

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
        PortSpec("weights", ("B", "H", "T", "T"), "floating", optional=True),
        PortSpec("query", ("B", "H", "T", "d"), "floating"),
        PortSpec("key", ("B", "H_kv", "T", "d"), "floating"),
        PortSpec("value", ("B", "H_kv", "T", "d"), "floating"),
    )

    num_kv_heads: int
    head_dim: int
    kv_dim: int
    group_size: int
    window_size: int
    use_bias: bool
    use_qk_norm: bool
    use_rope: bool
    use_output_gate: bool
    use_fused_projections: bool

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, window_size: int,
        dropout: float = 0.0, is_causal: bool = True, use_bias: bool = False,
        use_qk_norm: bool = False, use_rope: bool = False, max_seq_len: int = 2048,
        rope_base: float = 10000.0, rope: RotaryEmbedding | None = None,
        use_output_gate: bool = False, flash_attention: str | bool = "auto",
        use_fused_projections: bool = False,
    ) -> None:
        """Initialize projections and optional QK-Norm, shared RoPE, and sigmoid output gate."""
        super().__init__(model_dim=model_dim, num_heads=num_heads, dropout=dropout, is_causal=is_causal)  # noqa: E501
        if num_kv_heads <= 0 or model_dim % num_heads != 0 or num_heads % num_kv_heads != 0:
            raise ValueError(f"Invalid heads: D={model_dim}, H={num_heads}, H_kv={num_kv_heads}.")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")
        self.num_kv_heads, self.head_dim = num_kv_heads, model_dim // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.group_size, self.window_size = num_heads // num_kv_heads, window_size
        self.use_bias, self.use_qk_norm = use_bias, use_qk_norm
        self.use_rope, self.use_output_gate = use_rope, use_output_gate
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
        self.rope: RotaryEmbedding | None = (
            (rope if rope is not None else RotaryEmbedding(self.head_dim, max_seq_len, rope_base))
            if use_rope else None
        )
        self.output_gate: nn.Linear | None = (
            nn.Linear(model_dim, model_dim, bias=use_bias) if use_output_gate else None
        )
        self.fa_dispatch = FlashAttentionDispatch(
            mode=flash_attention, layer_name=f"swa_{window_size}"
        )

    def _build_bool_window_mask(self, seq_len: int, device: torch.device) -> Tensor:
        """Build compact boolean keep-mask (True=attend) of shape ``(1, 1, T, T)``."""
        positions = torch.arange(seq_len, device=device)  # (T,)
        distance = positions[:, None] - positions[None, :]  # (T, T): i - j
        allowed = (
            (distance >= 0) & (distance < self.window_size)
            if self.is_causal
            else distance.abs() < self.window_size
        )  # (T, T)
        return allowed[None, None, :, :]  # (1, 1, T, T)

    def _build_window_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build additive sliding-window mask of shape ``(1, 1, T, T)``."""
        allowed = self._build_bool_window_mask(seq_len, device).squeeze(0).squeeze(0)  # (T, T)
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)  # (T, T)
        return mask.masked_fill(~allowed, float("-inf"))[None, None, :, :]  # (1, 1, T, T)

    def _project_qkv_raw(
        self, tokens: Tensor, position_offset: int = 0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project tokens to query and un-repeated key/value heads."""
        if self.use_fused_projections:
            qkv = self.qkv_projection(tokens)  # (B, T, D + 2*kv_dim)
            q_raw, k_raw, v_raw = qkv.split((self.model_dim, self.kv_dim, self.kv_dim), dim=-1)
        else:
            q_raw = self.query_projection(tokens)  # (B, T, D)
            k_raw = self.key_projection(tokens)  # (B, T, H_kv * d)
            v_raw = self.value_projection(tokens)  # (B, T, H_kv * d)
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
        """Project tokens to query and repeated key/value heads."""
        query, key, value = self._project_qkv_raw(tokens, position_offset=position_offset)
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
        kv_cache = get_active_kv_cache()
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        # Step 2: project tokens into query and compact key/value heads (avoid K/V copy for GQA).
        query, key_kv, value_kv = self._project_qkv_raw(tokens, position_offset=pos_offset)
        # Step 3: attend over cached or current K/V (native GQA on CUDA Flash/SDPA paths).
        if kv_cache is not None:
            full_k_kv, full_v_kv = kv_cache.update(
                id(self), key_kv, value_kv, window_size=self.window_size
            )
            if seq_len == 1 and attention_mask is None:
                attended = FlashAttentionDispatch.sdpa_attention(
                    query, full_k_kv, full_v_kv, attn_mask=None, dropout_p=0.0, is_causal=False
                )  # (B, H_q, 1, d)
                weights = query.new_empty(0)
            else:
                attn_k = full_k_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T_kv, d)
                attn_v = full_v_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T_kv, d)
                off_mask = self._build_offset_mask(
                    seq_len, attn_k.shape[2], tokens.device, tokens.dtype,
                    window_size=self.window_size,
                )
                user_mask = self._prepare_mask(
                    attention_mask, batch_size, attn_k.shape[2], tokens.device, tokens.dtype
                )
                combined = self._combine_masks(off_mask, user_mask)
                scale = 1.0 / math.sqrt(self.head_dim)
                attended, weights = self._compute_attention(
                    query, attn_k, attn_v, scale, mask=combined
                )
                if attn_k.shape[2] != seq_len:
                    weights = query.new_empty(0)
        elif query.is_cuda and attention_mask is None and self.fa_dispatch.mode != "off":
            drop_p = self.dropout if self.training else 0.0
            native_flash_swa = (
                self.fa_dispatch.backend in ("fa4", "fa2")
                and query.dtype in (torch.bfloat16, torch.float16)
                and self.is_causal
            )
            attn_mask = (
                self._build_bool_window_mask(seq_len, tokens.device)
                if (not native_flash_swa and seq_len > self.window_size)
                else None
            )  # (1, 1, T, T) bool or None
            attended = self.fa_dispatch.forward(
                query,
                key_kv,
                value_kv,
                is_causal=self.is_causal,
                dropout_p=drop_p,
                window_size=self.window_size,
                attn_mask=attn_mask,
            )  # (B, H_q, T, d) native GQA without repeating K/V
            weights = query.new_empty(0)  # placeholder; fused kernel does not materialize (B,H,T,T)
        else:
            key = key_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
            value = value_kv.repeat_interleave(self.group_size, dim=1)  # (B, H_q, T, d)
            window_mask = self._build_window_mask(seq_len, tokens.device, tokens.dtype)  # (1,1,T,T)
            user_mask = self._prepare_mask(
                attention_mask, batch_size, seq_len, tokens.device, tokens.dtype
            )  # broadcastable (B, H, T, T) or None
            combined_mask = self._combine_masks(window_mask, user_mask)
            scale = 1.0 / math.sqrt(self.head_dim)
            attended, weights = self._compute_attention(
                query, key, value, scale, mask=combined_mask
            )  # (B, H_q, T, d), (B, H_q, T, T)
        # Step 4: merge heads, apply optional sigmoid gate, and project output.
        merged = (
            attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.model_dim)
        )  # (B, T, D)
        if self.output_gate is not None:
            gate = torch.sigmoid(self.output_gate(tokens))  # (B, T, D) post-SDPA sigmoid gate
            merged = merged * gate  # (B, T, D)
        output = self.output_projection(merged)  # (B, T, model_dim)
        return {
            "output": output, "weights": weights, "query": query, "key": key_kv, "value": value_kv,
        }
