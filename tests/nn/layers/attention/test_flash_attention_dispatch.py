"""Unit tests for FlashAttentionDispatch backend selection and SDPA fallback."""

import torch

from helion.nn.layers.attention.flash_attention_dispatch import FlashAttentionDispatch


def test_select_backend_cpu_uses_sdpa_and_runs_causal() -> None:
    """CPU always selects SDPA fallback and preserves (B, H, T, d) shape."""
    assert FlashAttentionDispatch.select_backend(torch.device("cpu")) == "sdpa"
    dispatch = FlashAttentionDispatch(torch.device("cpu"))
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    out = dispatch.forward(q, k, v, is_causal=True)
    assert out.shape == (2, 4, 8, 16)
    assert torch.isfinite(out).all()
