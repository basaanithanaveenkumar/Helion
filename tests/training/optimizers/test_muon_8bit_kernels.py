"""Unit tests for ``Muon8BitKernels`` numerical parity, multi-step compile, and fallback."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from helion.training.optimizers.adamw_8bit import (
    _dequantize_blockwise,
    _dequantize_v_uint8,
    _quantize_blockwise,
    _quantize_v_uint8,
)
from helion.training.optimizers.muon_8bit import Muon8Bit
from helion.training.optimizers.muon_8bit_kernels import _NS_A, _NS_B, _NS_C, Muon8BitKernels


def _ref_newton_schulz(gradient: torch.Tensor, steps: int) -> torch.Tensor:
    work = gradient.bfloat16()
    transposed = work.size(0) > work.size(1)
    if transposed:
        work = work.T
    work = work / (work.norm() + 1e-7)
    for _ in range(steps):
        gram = work @ work.T
        poly = _NS_B * gram + _NS_C * (gram @ gram)
        work = _NS_A * work + poly @ work
    if transposed:
        work = work.T
    return work.float()


@pytest.mark.parametrize("shape", [(16, 8), (8, 16)])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("weight_decay", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muon_step_and_apply_match_reference(
    shape: tuple[int, int],
    nesterov: bool,
    weight_decay: float,
    dtype: torch.dtype,
) -> None:
    """muon_step_fn and muon_apply_fn match reference eager formulas across shapes and dtypes."""
    torch.manual_seed(11)
    param = torch.randn(shape, dtype=dtype)
    grad = torch.randn(shape, dtype=dtype)
    block_size = 32
    init_buf = torch.randn(shape, dtype=torch.float32) * 0.25
    buf_q, buf_scale = _quantize_blockwise(init_buf, block_size)

    out_dim, in_dim = shape
    scale = math.sqrt(max(1.0, float(out_dim) / float(in_dim)))
    group: dict[str, Any] = {"lr": 0.02, "momentum": 0.95, "weight_decay": weight_decay}
    scalars = Muon8BitKernels.muon_scalars(group, scale, param.device)

    new_q, new_s, delta = Muon8BitKernels.muon_step_fn(
        param, grad, buf_q, buf_scale, scalars, block_size, nesterov, 5, out_dim > in_dim
    )
    new_p, app_q, app_s = Muon8BitKernels.muon_apply_fn(
        param, grad, buf_q, buf_scale, scalars, block_size, nesterov, 5, out_dim > in_dim
    )

    grad_f = grad.detach().float()
    ref_buf = 0.95 * _dequantize_blockwise(buf_q, buf_scale, block_size) + grad_f
    ref_q, ref_s = _quantize_blockwise(ref_buf, block_size)
    ref_update = grad_f + 0.95 * ref_buf if nesterov else ref_buf
    ref_ortho = _ref_newton_schulz(ref_update.view(out_dim, in_dim), 5).view_as(param)
    ref_delta = (-0.02 * scale) * ref_ortho
    ref_param = (param.float() * (1.0 - 0.02 * weight_decay) + ref_delta).to(dtype)

    assert torch.equal(new_q, ref_q)
    assert torch.equal(app_q, ref_q)
    torch.testing.assert_close(new_s, ref_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(app_s, ref_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(delta, ref_delta, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(new_p, ref_param, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("weight_decay", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adamw_step_and_apply_match_reference(
    weight_decay: float,
    dtype: torch.dtype,
) -> None:
    """adamw_step_fn and adamw_apply_fn match reference eager formulas across dtypes and wd."""
    torch.manual_seed(17)
    param = torch.randn(32, dtype=dtype)
    grad = torch.randn(32, dtype=dtype)
    block_size = 16
    m_q, m_scale = _quantize_blockwise(torch.randn(32) * 0.1, block_size)
    v_q, v_scale = _quantize_v_uint8(torch.rand(32) * 0.2, block_size)

    group: dict[str, Any] = {
        "lr": 1e-3,
        "adamw_lr": 1e-3,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": weight_decay,
    }
    step = 3
    scalars = Muon8BitKernels.adamw_scalars(group, step, param.device)

    new_m_q, new_m_s, new_v_q, new_v_s, delta = Muon8BitKernels.adamw_step_fn(
        grad, m_q, m_scale, v_q, v_scale, scalars, block_size
    )
    new_p, app_m_q, app_m_s, app_v_q, app_v_s = Muon8BitKernels.adamw_apply_fn(
        param, grad, m_q, m_scale, v_q, v_scale, scalars, block_size
    )

    grad_f = grad.detach().float()
    b1, b2, eps, lr = 0.9, 0.95, 1e-8, 1e-3
    ref_m = b1 * _dequantize_blockwise(m_q, m_scale, block_size) + (1.0 - b1) * grad_f
    ref_v = b2 * _dequantize_v_uint8(v_q, v_scale, block_size) + (1.0 - b2) * (grad_f * grad_f)
    ref_m_q, ref_m_s = _quantize_blockwise(ref_m, block_size)
    ref_v_q, ref_v_s = _quantize_v_uint8(ref_v, block_size)
    denom = ref_v.clamp_min(0.0).sqrt() * ((1.0 - b2**step) ** -0.5) + eps
    ref_delta = -(lr / (1.0 - b1**step)) * (ref_m / denom)
    ref_param = (param.float() * (1.0 - lr * weight_decay) + ref_delta).to(dtype)

    assert torch.equal(new_m_q, ref_m_q)
    assert torch.equal(app_m_q, ref_m_q)
    assert torch.equal(new_v_q, ref_v_q)
    assert torch.equal(app_v_q, ref_v_q)
    torch.testing.assert_close(new_m_s, ref_m_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(app_m_s, ref_m_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(new_v_s, ref_v_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(app_v_s, ref_v_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(delta, ref_delta, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(new_p, ref_param, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("use_kahan", [False, True])
def test_muon_8bit_multi_step_compile_vs_eager_parity_with_warmup_lr(use_kahan: bool) -> None:
    """Muon8Bit(use_compile=True) matches use_compile=False across changing warmup LRs."""
    torch.manual_seed(23)
    w_eager = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
    b_eager = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    w_comp = nn.Parameter(w_eager.detach().clone())
    b_comp = nn.Parameter(b_eager.detach().clone())

    opt_eager = Muon8Bit(
        [
            {"params": [w_eager], "use_muon": True, "lr": 0.01, "weight_decay": 0.05},
            {"params": [b_eager], "use_muon": False, "lr": 5e-4, "weight_decay": 0.05},
        ],
        block_size=16,
        use_kahan=use_kahan,
        use_compile=False,
    )
    opt_comp = Muon8Bit(
        [
            {"params": [w_comp], "use_muon": True, "lr": 0.01, "weight_decay": 0.05},
            {"params": [b_comp], "use_muon": False, "lr": 5e-4, "weight_decay": 0.05},
        ],
        block_size=16,
        use_kahan=use_kahan,
        use_compile=True,
    )

    for step_idx, lr_mult in enumerate((0.25, 0.5, 0.75, 1.0), start=1):
        g_w = torch.randn(16, 8, dtype=torch.bfloat16) * (0.1 * step_idx)
        g_b = torch.randn(16, dtype=torch.bfloat16) * (0.1 * step_idx)
        for opt, p_w, p_b in ((opt_eager, w_eager, b_eager), (opt_comp, w_comp, b_comp)):
            opt.param_groups[0]["lr"] = 0.02 * lr_mult
            opt.param_groups[1]["lr"] = 1e-3 * lr_mult
            p_w.grad = g_w.clone()
            p_b.grad = g_b.clone()
            opt.step()

    torch.testing.assert_close(w_comp, w_eager, atol=0.0, rtol=0.0)
    torch.testing.assert_close(b_comp, b_eager, atol=0.0, rtol=0.0)

    sd_eager, sd_comp = opt_eager.state_dict(), opt_comp.state_dict()
    assert set(sd_eager["state"].keys()) == set(sd_comp["state"].keys())
    for idx in sd_eager["state"]:
        st_e, st_c = sd_eager["state"][idx], sd_comp["state"][idx]
        assert set(st_e.keys()) == set(st_c.keys())
        for key in st_e:
            val_e, val_c = st_e[key], st_c[key]
            if isinstance(val_e, torch.Tensor):
                assert val_c.dtype == val_e.dtype
                torch.testing.assert_close(val_c, val_e, atol=0.0, rtol=0.0)
            else:
                assert val_c == val_e


def test_muon_8bit_kernels_dispatch_compile_failure_falls_back_to_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When torch.compile or first compiled call raises, kernel falls back to eager."""
    saved_compiled = dict(Muon8BitKernels._compiled)
    saved_warmed = set(Muon8BitKernels._warmed)
    saved_failed = set(Muon8BitKernels._failed)
    try:
        Muon8BitKernels._compiled.clear()
        Muon8BitKernels._warmed.clear()
        Muon8BitKernels._failed.clear()

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated compile failure")

        monkeypatch.setattr(torch, "compile", _boom)

        calls: list[torch.Tensor] = []

        def _eager_fn(x: torch.Tensor) -> torch.Tensor:
            calls.append(x)
            return x * 2.0

        inp = torch.tensor([1.0, 2.0])
        out = Muon8BitKernels._dispatch("test_op", _eager_fn, True, True, inp)
        assert "test_op" in Muon8BitKernels._failed
        assert "test_op" not in Muon8BitKernels._compiled
        assert len(calls) == 1
        torch.testing.assert_close(out, inp * 2.0)

        out2 = Muon8BitKernels._dispatch("test_op", _eager_fn, True, True, inp)
        assert len(calls) == 2
        torch.testing.assert_close(out2, inp * 2.0)

        # Simulate failure occurring lazily on the first compiled(*args) call.
        def _lazy_boom_compile(_fn: Any, **_kwargs: Any) -> Any:
            def _wrapped(*_a: Any) -> Any:
                raise RuntimeError("simulated first-call compile failure")
            return _wrapped

        monkeypatch.setattr(torch, "compile", _lazy_boom_compile)
        out3 = Muon8BitKernels._dispatch("test_lazy", _eager_fn, True, True, inp)
        assert "test_lazy" in Muon8BitKernels._failed
        assert "test_lazy" not in Muon8BitKernels._compiled
        assert "test_lazy" not in Muon8BitKernels._warmed
        assert len(calls) == 3
        torch.testing.assert_close(out3, inp * 2.0)
    finally:
        Muon8BitKernels._compiled.clear()
        Muon8BitKernels._compiled.update(saved_compiled)
        Muon8BitKernels._warmed.clear()
        Muon8BitKernels._warmed.update(saved_warmed)
        Muon8BitKernels._failed.clear()
        Muon8BitKernels._failed.update(saved_failed)


def test_inplace_apply_kernels_match_functional_and_preserve_storage() -> None:
    """muon_apply_inplace_fn and adamw_apply_inplace_fn mutate nn.Parameter storage in-place."""
    torch.manual_seed(31)
    p_m = nn.Parameter(torch.randn(16, 8))
    g_m = torch.randn(16, 8)
    bq, bs = _quantize_blockwise(torch.randn(16, 8) * 0.2, 32)
    scale = math.sqrt(2.0)
    m_scalars = Muon8BitKernels.muon_scalars(
        {"lr": 0.02, "momentum": 0.95, "weight_decay": 0.01}, scale, p_m.device
    )
    ref_p, ref_q, ref_s = Muon8BitKernels.muon_apply_fn(
        p_m.detach(), g_m, bq, bs, m_scalars, 32, True, 5, True
    )
    p_ptr, q_ptr, s_ptr = p_m.data_ptr(), bq.data_ptr(), bs.data_ptr()
    with torch.no_grad():
        Muon8BitKernels.muon_apply_inplace_fn(
            p_m.detach(), g_m, bq, bs, m_scalars, 32, True, 5, True
        )
    assert (p_m.data_ptr(), bq.data_ptr(), bs.data_ptr()) == (p_ptr, q_ptr, s_ptr)
    assert torch.equal(p_m, ref_p) and torch.equal(bq, ref_q) and torch.equal(bs, ref_s)

    p_a = nn.Parameter(torch.randn(32))
    g_a = torch.randn(32)
    mq, ms = _quantize_blockwise(torch.randn(32) * 0.1, 16)
    vq, vs = _quantize_v_uint8(torch.rand(32) * 0.2, 16)
    a_scalars = Muon8BitKernels.adamw_scalars(
        {"lr": 1e-3, "adamw_lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01},
        2,
        p_a.device,
    )
    r_pa, r_mq, r_ms, r_vq, r_vs = Muon8BitKernels.adamw_apply_fn(
        p_a.detach(), g_a, mq, ms, vq, vs, a_scalars, 16
    )
    ptrs = (p_a.data_ptr(), mq.data_ptr(), ms.data_ptr(), vq.data_ptr(), vs.data_ptr())
    with torch.no_grad():
        Muon8BitKernels.adamw_apply_inplace_fn(
            p_a.detach(), g_a, mq, ms, vq, vs, a_scalars, 16
        )
    assert (p_a.data_ptr(), mq.data_ptr(), ms.data_ptr(), vq.data_ptr(), vs.data_ptr()) == ptrs
    assert torch.equal(p_a, r_pa) and torch.equal(mq, r_mq) and torch.equal(ms, r_ms)
    assert torch.equal(vq, r_vq) and torch.equal(vs, r_vs)
