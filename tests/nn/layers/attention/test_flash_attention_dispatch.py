"""Unit tests for FlashAttentionDispatch backend selection and SDPA fallback."""

import types
from typing import Any

import pytest
import torch
import torch.nn.functional as F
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


def test_sdpa_native_gqa_matches_repeated_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    """FlashAttentionDispatch SDPA path with H_kv < H_q matches repeated K/V on 2.5+ and 2.4."""
    torch.manual_seed(19)
    dispatch = FlashAttentionDispatch(torch.device("cpu"), mode="sdpa", layer_name="gqa")
    q = torch.randn(2, 6, 8, 16)
    k_kv = torch.randn(2, 2, 8, 16)
    v_kv = torch.randn(2, 2, 8, 16)
    out_gqa = dispatch.forward(q, k_kv, v_kv, is_causal=True)
    out_rep = dispatch.forward(
        q, k_kv.repeat_interleave(3, dim=1), v_kv.repeat_interleave(3, dim=1), is_causal=True
    )
    assert out_gqa.shape == (2, 6, 8, 16)
    torch.testing.assert_close(out_gqa, out_rep, atol=1e-6, rtol=1e-6)

    monkeypatch.setattr(fad, "_SDPA_SUPPORTS_GQA", False)
    out_compat = dispatch.forward(q, k_kv, v_kv, is_causal=True)
    torch.testing.assert_close(out_compat, out_rep, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("gpu_name", "sm_cap"),
    [
        ("RTX 3060", (8, 6)),
        ("A100 80GB", (8, 0)),
        ("RTX 6000 PRO", (12, 0)),
    ],
)
def test_target_gpu_dispatch_bf16_native_gqa_forward_backward(
    monkeypatch: pytest.MonkeyPatch,
    gpu_name: str,
    sm_cap: tuple[int, int],
) -> None:
    """Spec: 3 target GPUs run BF16 native GQA forward/backward matching repeated-KV SDPA."""
    torch.manual_seed(31)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *_args, **_kwargs: sm_cap,
    )
    monkeypatch.setattr(
        FlashAttentionDispatch,
        "_has_module",
        staticmethod(lambda *_args, **_kwargs: False),
    )
    dispatch = FlashAttentionDispatch(
        torch.device("cuda"), mode="auto", layer_name=f"gqa_{gpu_name}"
    )
    assert dispatch.backend == "sdpa"

    batch_size, num_q_heads, num_kv_heads, seq_len, head_dim = 2, 24, 8, 16, 32
    q_base = torch.randn(batch_size, num_q_heads, seq_len, head_dim, dtype=torch.bfloat16)
    k_base = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, dtype=torch.bfloat16)
    v_base = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, dtype=torch.bfloat16)

    q = q_base.clone().requires_grad_(True)
    k = k_base.clone().requires_grad_(True)
    v = v_base.clone().requires_grad_(True)
    out = dispatch.forward(q, k, v, is_causal=True)
    out.float().pow(2).mean().backward()

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    group_size = num_q_heads // num_kv_heads
    out_ref = F.scaled_dot_product_attention(
        q_ref,
        k_ref.repeat_interleave(group_size, dim=1),
        v_ref.repeat_interleave(group_size, dim=1),
        is_causal=True,
    )
    out_ref.float().pow(2).mean().backward()

    assert out.shape == (batch_size, num_q_heads, seq_len, head_dim)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    assert q_ref.grad is not None and k_ref.grad is not None and v_ref.grad is not None

    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=2e-2, rtol=2e-2)
