"""Shared base class for scaled dot-product attention layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AttentionBase(nn.Module):
    """Base module providing input validation, mask normalization, and softmax attention."""

    model_dim: int
    num_heads: int
    dropout: float
    is_causal: bool

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        is_causal: bool = True,
    ) -> None:
        """Validate common attention hyperparameters."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.is_causal = is_causal

    def _validate_tokens(self, tokens: Tensor) -> None:
        """Raise ``ValueError`` if ``tokens`` is not 3D or last dim != ``model_dim``."""
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be 3D (B, T, D), got shape {tuple(tokens.shape)}.")
        if tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"tokens last dim must equal model_dim={self.model_dim}, "
                f"got {tokens.shape[-1]}."
            )

    def _split_heads(self, tensor: Tensor, num_heads: int, head_dim: int) -> Tensor:
        """Reshape ``(B, T, num_heads * head_dim)`` to ``(B, num_heads, T, head_dim)``."""
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    def _prepare_bool_mask(
        self,
        mask: Tensor,
        batch_size: int,
        seq_len: int,
        dtype: torch.dtype,
    ) -> Tensor:
        """Convert a boolean keep-mask (True=attend) into a broadcastable additive mask."""
        shape = tuple(mask.shape)
        if mask.ndim == 2 and shape == (batch_size, seq_len):
            expanded = mask[:, None, None, :]  # (B, 1, 1, T)
        elif mask.ndim == 2 and shape == (seq_len, seq_len):
            expanded = mask[None, None, :, :]  # (1, 1, T, T)
        elif mask.ndim == 4 and shape[0] == batch_size and shape[-1] == seq_len:
            if shape[1] not in (1, self.num_heads) or shape[2] not in (1, seq_len):
                raise ValueError(f"Unsupported bool attention_mask shape {shape}.")
            expanded = mask
        else:
            raise ValueError(f"Unsupported bool attention_mask shape {shape}.")
        additive = torch.zeros_like(expanded, dtype=dtype)  # broadcast shape
        return additive.masked_fill(~expanded, float("-inf"))

    def _prepare_mask(
        self,
        attention_mask: Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor | None:
        """Convert supported bool or additive masks to a broadcastable additive mask."""
        if attention_mask is None:
            return None
        mask = attention_mask.to(device=device)
        if mask.dtype == torch.bool:
            return self._prepare_bool_mask(mask, batch_size, seq_len, dtype)
        if not mask.is_floating_point():
            raise ValueError(f"attention_mask must be bool or floating, got {mask.dtype}.")
        shape = tuple(mask.shape)
        if mask.ndim == 2 and shape == (seq_len, seq_len):
            return mask[None, None, :, :].to(dtype=dtype)  # (1, 1, T, T)
        if mask.ndim == 4 and shape[-2:] == (seq_len, seq_len):
            if shape[0] in (1, batch_size) and shape[1] in (1, self.num_heads):
                return mask.to(dtype=dtype)
        raise ValueError(f"Unsupported floating attention_mask shape {shape}.")

    def _combine_masks(
        self,
        base_mask: Tensor | None,
        extra_mask: Tensor | None,
    ) -> Tensor | None:
        """Combine two broadcastable additive masks."""
        if base_mask is None:
            return extra_mask
        if extra_mask is None:
            return base_mask
        return base_mask + extra_mask

    def _build_causal_mask(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build upper-triangular causal additive mask of shape ``(1, 1, T, T)``."""
        upper = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )  # (T, T)
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=dtype)  # (T, T)
        return mask.masked_fill(upper, float("-inf"))[None, None, :, :]  # (1, 1, T, T)

    def _build_offset_mask(
        self,
        q_len: int,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        window_size: int | None = None,
    ) -> Tensor | None:
        """Build additive mask for KV-cached attention where query starts at ``kv_len - q_len``."""
        if q_len == 1:
            return None
        if not self.is_causal and window_size is None:
            return None
        offset = kv_len - q_len
        q_pos = torch.arange(offset, kv_len, device=device)[:, None]  # (T_q, 1)
        k_pos = torch.arange(kv_len, device=device)[None, :]  # (1, T_kv)
        diff = q_pos - k_pos  # (T_q, T_kv)
        if window_size is not None:
            allowed = (
                (diff >= 0) & (diff < window_size)
                if self.is_causal
                else diff.abs() < window_size
            )  # (T_q, T_kv)
        else:
            allowed = diff >= 0  # (T_q, T_kv)
        mask = torch.zeros(q_len, kv_len, device=device, dtype=dtype)  # (T_q, T_kv)
        return mask.masked_fill(~allowed, float("-inf"))[None, None, :, :]  # (1, 1, T_q, T_kv)

    def _compute_attention_with_stats(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        scale: float,
        mask: Tensor | None = None,
        logit_softcap: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute scaled dot-product attention returning ``(attended, weights, logit_max)``."""
        # Step 1: compute scaled dot-product attention scores.
        scores = (query @ key.transpose(-2, -1)) * scale  # (B, H, T, T)
        # Step 2: optionally apply tanh soft-capping before masking.
        if logit_softcap is not None:
            scores = logit_softcap * torch.tanh(scores / logit_softcap)  # (B, H, T, T)
        logit_max = scores.detach().abs().max()  # () max pre-mask abs attention logit
        # Step 3: apply additive mask if provided.
        if mask is not None:
            scores = scores + mask  # (B, H, T, T)
        # Step 4: softmax in float32 for stability, zeroing fully masked rows.
        weights = torch.softmax(scores.float(), dim=-1)  # (B, H, T, T)
        weights = torch.nan_to_num(weights, nan=0.0).to(dtype=query.dtype)  # (B, H, T, T)
        # Step 5: apply dropout only during training and mix values.
        dropped = F.dropout(weights, p=self.dropout, training=self.training)  # (B, H, T, T)
        attended = dropped @ value  # (B, H, T, d_v)
        return attended, weights, logit_max

    def _compute_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        scale: float,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute scaled dot-product attention with float32 softmax and nan-safe rows."""
        attended, weights, _ = self._compute_attention_with_stats(query, key, value, scale, mask)
        return attended, weights
