"""Unit tests for FlashAttentionDispatch backend selection and SDPA fallback."""

import pytest
import torch
from loguru import logger

from helion.nn.layers.attention.flash_attention_dispatch import FlashAttentionDispatch


def test_select_backend_cpu_uses_sdpa_and_runs_causal() -> None:
    """CPU always selects SDPA fallback and preserves (B, H, T, d) shape."""
    messages: list[str] = []
    hid = logger.add(messages.append, format="{message}")
    try:
        assert FlashAttentionDispatch.select_backend(torch.device("cpu")) == "sdpa"
        dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="auto", layer_name="swa_1024")
        assert dispatch.backend == "sdpa"
        FlashAttentionDispatch(torch.device("cpu"), mode=False, layer_name="mla")
    finally:
        logger.remove(hid)
    assert any("FlashAttention dropped" in m and "swa_1024" in m for m in messages)
    assert any("FlashAttention disabled" in m and "mla" in m for m in messages)
    with pytest.raises(ValueError):
        FlashAttentionDispatch(torch.device("cpu"), mode="invalid_backend")

    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    out = dispatch.forward(q, k, v, is_causal=True)
    assert out.shape == (2, 4, 8, 16)
    assert torch.isfinite(out).all()


def test_sdpa_bool_attn_mask_matches_causal() -> None:
    """Passing a lower-triangular bool attn_mask matches is_causal=True on SDPA."""
    torch.manual_seed(7)
    dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa", layer_name="swa")
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    causal_bool = torch.tril(torch.ones(8, 8, dtype=torch.bool))[None, None, :, :]
    out_causal = dispatch.forward(q, k, v, is_causal=True)
    out_masked = dispatch.forward(q, k, v, is_causal=True, attn_mask=causal_bool)
    torch.testing.assert_close(out_masked, out_causal, atol=1e-6, rtol=1e-6)


def test_swa_masked_sdpa_warns_once() -> None:
    """SWA masked fallback logs a warning once when standalone FA2/FA4 is unavailable."""
    messages: list[str] = []
    hid = logger.add(messages.append, format="{message}")
    try:
        dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa", layer_name="swa_1024")
        q = torch.randn(1, 2, 4, 8)
        mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))[None, None, :, :]
        dispatch.forward(q, q, q, is_causal=True, window_size=2, attn_mask=mask)
        dispatch.forward(q, q, q, is_causal=True, window_size=2, attn_mask=mask)
    finally:
        logger.remove(hid)
    warnings = [m for m in messages if "requires standalone flash-attn" in m and "swa_1024" in m]
    assert len(warnings) == 1


def test_select_backend_logs_each_distinct_message_once() -> None:
    """Repeated per-layer picks (build + ModelPreparer) emit a single log line per message."""
    from loguru import logger

    from helion.nn.layers.attention import flash_attention_dispatch as fad

    fad._LOGGED_MESSAGES.clear()
    lines: list[str] = []
    sink_id = logger.add(lambda m: lines.append(str(m)), level="INFO")
    try:
        for _ in range(5):
            FlashAttentionDispatch.select_backend(torch.device("cpu"), layer_name="gqa")
    finally:
        logger.remove(sink_id)
    assert sum("[gqa]" in line for line in lines) == 1
