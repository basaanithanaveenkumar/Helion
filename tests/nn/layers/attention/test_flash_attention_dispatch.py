"""Unit tests for FlashAttentionDispatch backend selection and SDPA fallback."""

import types
from typing import Any

import pytest
import torch
from loguru import logger

from helion.nn.layers.attention import flash_attention_dispatch as fad
from helion.nn.layers.attention.flash_attention_dispatch import FlashAttentionDispatch


def test_select_backend_cpu_uses_sdpa_and_runs_causal() -> None:
    """CPU always selects SDPA fallback and preserves (B, H, T, d) shape."""
    fad._LOGGED_MESSAGES.clear()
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
    fad._LOGGED_MESSAGES.clear()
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


def test_call_flash_handles_fa4_without_dropout_p_and_tuple_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_call_flash omits dropout_p and unpacks (out, lse) tuple for FA4-style signatures."""
    captured: dict[str, Any] = {}

    def _fa4_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = False,
        window_size: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        captured["q_shape"] = q.shape
        captured["causal"] = causal
        captured["window_size"] = window_size
        lse = torch.zeros(q.shape[0], q.shape[2], q.shape[1])
        return q * 2.0, lse

    monkeypatch.setattr(
        "importlib.import_module",
        lambda _name: types.SimpleNamespace(flash_attn_func=_fa4_func),
    )
    dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa")
    q = torch.randn(2, 4, 8, 16)
    out = dispatch._call_flash("flash_attn.cute", q, q, q, True, 0.0, (3, 0))
    assert captured == {"q_shape": (2, 8, 4, 16), "causal": True, "window_size": (3, 0)}
    assert out.shape == (2, 4, 8, 16)
    torch.testing.assert_close(out, q * 2.0)


def test_call_flash_raises_when_dropout_p_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_call_flash raises ValueError if dropout_p > 0.0 and kernel omits dropout_p."""

    def _fa4_no_dropout(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = False,
    ) -> torch.Tensor:
        return q

    monkeypatch.setattr(
        "importlib.import_module",
        lambda _name: types.SimpleNamespace(flash_attn_func=_fa4_no_dropout),
    )
    dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa")
    q = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="dropout_p"):
        dispatch._call_flash("flash_attn.cute", q, q, q, True, 0.1, None)


def test_call_flash_passes_dropout_p_when_accepted_or_var_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_call_flash passes dropout_p to kernels accepting it explicitly or via **kwargs."""
    seen: list[float] = []

    def _fa2_explicit(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        dropout_p: float = 0.0,
        causal: bool = False,
    ) -> torch.Tensor:
        seen.append(dropout_p)
        return q

    def _fa2_var_kwargs(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        seen.append(float(kwargs["dropout_p"]))
        return q

    import importlib

    dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa")
    q = torch.randn(1, 2, 4, 8)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda _name: types.SimpleNamespace(flash_attn_func=_fa2_explicit),
    )
    dispatch._call_flash("flash_attn", q, q, q, True, 0.15, None)

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda _name: types.SimpleNamespace(flash_attn_func=_fa2_var_kwargs),
    )
    dispatch._call_flash("flash_attn", q, q, q, True, 0.25, None)
    assert seen == [0.15, 0.25]
