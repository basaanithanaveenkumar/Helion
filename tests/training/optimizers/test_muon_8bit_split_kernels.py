"""Contract tests for split fused orthogonalization across Muon, Muon8Bit, and split kernels."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.training.optimizers.muon_8bit_builder import Muon8BitBuilder
from helion.training.optimizers.muon_8bit_split_kernels import Muon8BitSplitKernels
from helion.training.optimizers.muon_builder import MuonBuilder


class _AttentionFfnPair(nn.Module):
    """Minimal module combining GroupedQueryAttention and SwiGLU for fused-vs-unfused parity."""

    def __init__(self, use_fused: bool) -> None:
        super().__init__()
        self.attn = GroupedQueryAttention(
            model_dim=256,
            num_heads=4,
            num_kv_heads=2,
            use_fused_projections=use_fused,
        )
        self.ffn = SwiGLU(
            model_dim=256,
            hidden_dim=512,
            use_fused_projections=use_fused,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(x)
        if isinstance(attn_out, dict):
            attn_out = attn_out["output"]
        ffn_out = self.ffn(attn_out)
        if isinstance(ffn_out, dict):
            ffn_out = ffn_out["output"]
        return ffn_out


def _make_matched_pair(seed: int = 123) -> tuple[_AttentionFfnPair, _AttentionFfnPair]:
    """Create unfused and fused modules with bit-identical initial weights."""
    torch.manual_seed(seed)
    unfused = _AttentionFfnPair(use_fused=False)
    fused = _AttentionFfnPair(use_fused=True)

    with torch.no_grad():
        fused.attn.qkv_projection.weight.copy_(
            torch.cat(
                [
                    unfused.attn.query_projection.weight,
                    unfused.attn.key_projection.weight,
                    unfused.attn.value_projection.weight,
                ],
                dim=0,
            )
        )
        fused.attn.output_projection.weight.copy_(unfused.attn.output_projection.weight)
        fused.ffn.gate_up.weight.copy_(
            torch.cat([unfused.ffn.gate.weight, unfused.ffn.up.weight], dim=0)
        )
        fused.ffn.down.weight.copy_(unfused.ffn.down.weight)

    return unfused, fused


def _copy_grads_unfused_to_fused(unfused: _AttentionFfnPair, fused: _AttentionFfnPair) -> None:
    """Copy exact gradients from unfused sub-matrices into fused parameter gradients."""
    assert unfused.attn.query_projection.weight.grad is not None
    assert unfused.attn.key_projection.weight.grad is not None
    assert unfused.attn.value_projection.weight.grad is not None
    assert unfused.attn.output_projection.weight.grad is not None
    assert unfused.ffn.gate.weight.grad is not None
    assert unfused.ffn.up.weight.grad is not None
    assert unfused.ffn.down.weight.grad is not None

    fused.attn.qkv_projection.weight.grad = torch.cat(
        [
            unfused.attn.query_projection.weight.grad,
            unfused.attn.key_projection.weight.grad,
            unfused.attn.value_projection.weight.grad,
        ],
        dim=0,
    ).clone()
    fused.attn.output_projection.weight.grad = unfused.attn.output_projection.weight.grad.clone()
    fused.ffn.gate_up.weight.grad = torch.cat(
        [unfused.ffn.gate.weight.grad, unfused.ffn.up.weight.grad],
        dim=0,
    ).clone()
    fused.ffn.down.weight.grad = unfused.ffn.down.weight.grad.clone()


def _run_matched_steps(
    unfused: _AttentionFfnPair,
    opt_unfused: torch.optim.Optimizer,
    fused_models_and_opts: list[tuple[_AttentionFfnPair, torch.optim.Optimizer]],
    inputs: list[torch.Tensor],
    targets: list[torch.Tensor],
) -> None:
    """Run deterministic steps with identical gradients across unfused and fused models."""
    for x, target in zip(inputs, targets, strict=True):
        opt_unfused.zero_grad(set_to_none=True)
        out = unfused(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        for fused_model, fused_opt in fused_models_and_opts:
            fused_opt.zero_grad(set_to_none=True)
            _copy_grads_unfused_to_fused(unfused, fused_model)
        opt_unfused.step()
        for _, fused_opt in fused_models_and_opts:
            fused_opt.step()


def _run_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: list[torch.Tensor],
    targets: list[torch.Tensor],
) -> None:
    """Run deterministic forward/backward/step iterations on identical inputs and targets."""
    for x, target in zip(inputs, targets, strict=True):
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        optimizer.step()


def _make_step_batches(
    num_steps: int = 3,
    seed: int = 999,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    inputs = [torch.randn(2, 8, 256, generator=gen) for _ in range(num_steps)]
    targets = [torch.randn(2, 8, 256, generator=gen) for _ in range(num_steps)]
    return inputs, targets


def _assert_fused_matches_unfused(
    unfused: _AttentionFfnPair,
    fused: _AttentionFfnPair,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    """Assert every sub-matrix (Q, K, V, gate, up) matches unfused weights."""
    q_w, k_w, v_w = fused.attn.qkv_projection.weight.split((256, 128, 128), dim=0)
    gate_w, up_w = fused.ffn.gate_up.weight.split((512, 512), dim=0)

    torch.testing.assert_close(q_w, unfused.attn.query_projection.weight, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_w, unfused.attn.key_projection.weight, atol=atol, rtol=rtol)
    torch.testing.assert_close(v_w, unfused.attn.value_projection.weight, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        fused.attn.output_projection.weight,
        unfused.attn.output_projection.weight,
        atol=atol,
        rtol=rtol,
    )
    torch.testing.assert_close(gate_w, unfused.ffn.gate.weight, atol=atol, rtol=rtol)
    torch.testing.assert_close(up_w, unfused.ffn.up.weight, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        fused.ffn.down.weight,
        unfused.ffn.down.weight,
        atol=atol,
        rtol=rtol,
    )


def test_muon_builder_split_fused_matches_unfused_exact_parity() -> None:
    """MuonBuilder(split_fused_projections=True) matches unfused Q/K/V/gate/up across 3 steps."""
    unfused, fused_split = _make_matched_pair(seed=101)
    _, fused_joint = _make_matched_pair(seed=101)
    inputs, targets = _make_step_batches(num_steps=3, seed=202)

    opt_unfused = MuonBuilder(split_fused_projections=True).build(unfused)
    opt_fused_split = MuonBuilder(split_fused_projections=True).build(fused_split)
    opt_fused_joint = MuonBuilder(split_fused_projections=False).build(fused_joint)

    _run_matched_steps(
        unfused,
        opt_unfused,
        [(fused_split, opt_fused_split), (fused_joint, opt_fused_joint)],
        inputs,
        targets,
    )

    _assert_fused_matches_unfused(unfused, fused_split, atol=1e-5, rtol=1e-5)

    qkv_diff = (
        fused_split.attn.qkv_projection.weight - fused_joint.attn.qkv_projection.weight
    ).abs().max()
    gate_up_diff = (fused_split.ffn.gate_up.weight - fused_joint.ffn.gate_up.weight).abs().max()
    assert qkv_diff.item() > 1e-4
    assert gate_up_diff.item() > 1e-4


@pytest.mark.parametrize("use_kahan", [False, True])
def test_muon_8bit_builder_split_fused_matches_unfused_exact_parity(use_kahan: bool) -> None:
    """Muon8BitBuilder(split_fused_projections=True) matches unfused for both use_kahan modes."""
    unfused, fused_split = _make_matched_pair(seed=303)
    _, fused_joint = _make_matched_pair(seed=303)
    inputs, targets = _make_step_batches(num_steps=3, seed=404)

    opt_unfused = Muon8BitBuilder(
        block_size=256,
        use_kahan=use_kahan,
        split_fused_projections=True,
    ).build(unfused)
    opt_fused_split = Muon8BitBuilder(
        block_size=256,
        use_kahan=use_kahan,
        split_fused_projections=True,
    ).build(fused_split)
    opt_fused_joint = Muon8BitBuilder(
        block_size=256,
        use_kahan=use_kahan,
        split_fused_projections=False,
    ).build(fused_joint)

    _run_matched_steps(
        unfused,
        opt_unfused,
        [(fused_split, opt_fused_split), (fused_joint, opt_fused_joint)],
        inputs,
        targets,
    )

    _assert_fused_matches_unfused(unfused, fused_split, atol=1e-5, rtol=1e-5)

    qkv_diff = (
        fused_split.attn.qkv_projection.weight - fused_joint.attn.qkv_projection.weight
    ).abs().max()
    gate_up_diff = (fused_split.ffn.gate_up.weight - fused_joint.ffn.gate_up.weight).abs().max()
    assert qkv_diff.item() > 1e-4
    assert gate_up_diff.item() > 1e-4


@pytest.mark.parametrize(
    ("src_split", "dst_split"),
    [
        (False, True),
        (True, False),
    ],
)
def test_muon_8bit_state_dict_compatible_across_split_flag(
    src_split: bool,
    dst_split: bool,
) -> None:
    """state_dict transfers cleanly between split_fused_projections=False and True."""
    _, model_src = _make_matched_pair(seed=505)
    _, model_dst = _make_matched_pair(seed=505)
    inputs, targets = _make_step_batches(num_steps=2, seed=606)

    opt_src = Muon8BitBuilder(block_size=256, split_fused_projections=src_split).build(model_src)
    _run_steps(model_src, opt_src, inputs[:1], targets[:1])
    sd_src = opt_src.state_dict()

    opt_dst = Muon8BitBuilder(block_size=256, split_fused_projections=dst_split).build(model_dst)
    assert len(opt_dst.param_groups) == len(opt_src.param_groups)

    opt_dst.load_state_dict(sd_src)
    sd_dst = opt_dst.state_dict()
    assert len(sd_dst["param_groups"]) == len(sd_src["param_groups"])
    assert set(sd_dst["state"].keys()) == set(sd_src["state"].keys())
    for idx in sd_src["state"]:
        st_src = sd_src["state"][idx]
        st_dst = sd_dst["state"][idx]
        assert set(st_dst.keys()) == set(st_src.keys())
        for key, val_src in st_src.items():
            val_dst = st_dst[key]
            if isinstance(val_src, torch.Tensor):
                assert isinstance(val_dst, torch.Tensor)
                assert val_dst.shape == val_src.shape
                assert val_dst.dtype == val_src.dtype

    _run_steps(model_dst, opt_dst, inputs[1:], targets[1:])
    for param in model_dst.parameters():
        assert torch.isfinite(param).all()


def test_muon_8bit_split_kernels_compile_failure_falls_back_to_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When torch.compile or lazy first compiled call raises, Muon8BitSplitKernels falls back."""
    saved_compiled = dict(Muon8BitSplitKernels._compiled)
    saved_warmed = set(Muon8BitSplitKernels._warmed)
    saved_failed = set(Muon8BitSplitKernels._failed)
    try:
        Muon8BitSplitKernels._compiled.clear()
        Muon8BitSplitKernels._warmed.clear()
        Muon8BitSplitKernels._failed.clear()

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated compile failure")

        monkeypatch.setattr(torch, "compile", _boom)

        calls: list[torch.Tensor] = []

        def _eager_fn(x: torch.Tensor) -> torch.Tensor:
            calls.append(x)
            return x * 3.0

        inp = torch.tensor([1.0, -2.0, 4.0])
        out = Muon8BitSplitKernels._dispatch("test_split_op", _eager_fn, True, True, inp)
        assert "test_split_op" in Muon8BitSplitKernels._failed
        assert "test_split_op" not in Muon8BitSplitKernels._compiled
        assert len(calls) == 1
        torch.testing.assert_close(out, inp * 3.0)

        out2 = Muon8BitSplitKernels._dispatch("test_split_op", _eager_fn, True, True, inp)
        assert len(calls) == 2
        torch.testing.assert_close(out2, inp * 3.0)

        def _lazy_boom_compile(_fn: Any, **_kwargs: Any) -> Any:
            def _wrapped(*_a: Any) -> Any:
                raise RuntimeError("simulated lazy first-call compile failure")

            return _wrapped

        monkeypatch.setattr(torch, "compile", _lazy_boom_compile)
        out3 = Muon8BitSplitKernels._dispatch("test_split_lazy", _eager_fn, True, True, inp)
        assert "test_split_lazy" in Muon8BitSplitKernels._failed
        assert "test_split_lazy" not in Muon8BitSplitKernels._compiled
        assert "test_split_lazy" not in Muon8BitSplitKernels._warmed
        assert len(calls) == 3
        torch.testing.assert_close(out3, inp * 3.0)
    finally:
        Muon8BitSplitKernels._compiled.clear()
        Muon8BitSplitKernels._compiled.update(saved_compiled)
        Muon8BitSplitKernels._warmed.clear()
        Muon8BitSplitKernels._warmed.update(saved_warmed)
        Muon8BitSplitKernels._failed.clear()
        Muon8BitSplitKernels._failed.update(saved_failed)
