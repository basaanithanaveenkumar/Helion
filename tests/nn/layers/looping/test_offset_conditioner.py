"""Unit tests for OffsetConditioner (Spec Section 2.1)."""

import math

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.offset_conditioner import OffsetConditioner


def test_registered_in_layers_and_ports() -> None:
    """Spec 2.1: OffsetConditioner is registered under 'offset_conditioner' with exact ports."""
    assert LAYERS.get("offset_conditioner") is OffsetConditioner
    assert OffsetConditioner.input_ports == ()
    assert tuple(p.name for p in OffsetConditioner.output_ports) == (
        "offset_embed",
        "offset_cond",
    )
    assert OffsetConditioner.output_ports[0].shape == (1, 1, "O")
    assert OffsetConditioner.output_ports[1].shape == (1, 1, "C")


def test_shapes_zero_init_cond_determinism_and_distinct_offsets() -> None:
    """Spec 2.1: outputs (1,1,O) and (1,1,C), zero-init o_cond, deterministic, distinct per idx."""
    torch.manual_seed(17)
    cond_a = OffsetConditioner(offset_dim=32, d_cond=16, emb_dim=16)
    torch.manual_seed(17)
    cond_b = OffsetConditioner(offset_dim=32, d_cond=16, emb_dim=16)

    o_norm_0, o_cond_0 = cond_a(0, 4)
    o_norm_0_b, o_cond_0_b = cond_b(0, 4)
    assert o_norm_0.shape == (1, 1, 32)
    assert o_cond_0.shape == (1, 1, 16)
    assert torch.count_nonzero(o_cond_0).item() == 0
    assert torch.count_nonzero(cond_a.cond_proj.weight).item() == 0
    torch.testing.assert_close(o_norm_0, o_norm_0_b, atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_cond_0, o_cond_0_b, atol=0.0, rtol=0.0)

    o_norm_1, _ = cond_a(1, 4)
    o_norm_3, _ = cond_a(3, 4)
    assert not torch.allclose(o_norm_0, o_norm_1)
    assert not torch.allclose(o_norm_1, o_norm_3)


def test_eval_no_grad_cache_and_invalidation() -> None:
    """Spec 2.1: eval+no_grad caches detached tensors; train(True) and clear_cache() invalidate."""
    torch.manual_seed(23)
    cond = OffsetConditioner(offset_dim=16, d_cond=8, emb_dim=8)
    cond.eval()

    with torch.no_grad():
        first_norm, first_cond = cond(0, 4)
        second_norm, second_cond = cond(0, 4)
    assert first_norm is second_norm
    assert first_cond is second_cond

    cond.clear_cache()
    with torch.no_grad():
        after_clear_norm, _ = cond(0, 4)
    assert after_clear_norm is not first_norm
    torch.testing.assert_close(after_clear_norm, first_norm, atol=0.0, rtol=0.0)

    cond.train(True)
    cond.eval()
    with torch.no_grad():
        after_train_norm, _ = cond(0, 4)
    assert after_train_norm is not after_clear_norm


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offset_dim": 0},
        {"offset_dim": -4},
        {"offset_dim": True},
        {"offset_dim": 16.0},
        {"d_cond": 0},
        {"d_cond": -2},
        {"d_cond": False},
        {"d_cond": "8"},
        {"emb_dim": 0},
        {"emb_dim": -8},
        {"emb_dim": True},
        {"emb_dim": 15},
        {"norm_eps": 0.0},
        {"norm_eps": -1e-6},
        {"norm_eps": math.nan},
        {"norm_eps": math.inf},
    ],
)
def test_init_rejects_invalid_arguments(kwargs: dict[str, object]) -> None:
    """Spec 2.1: __init__ rejects bool/non-int/<=0 dims, odd emb_dim, bad norm_eps."""
    base: dict[str, object] = {"offset_dim": 16, "d_cond": 8, "emb_dim": 8, "norm_eps": 1e-6}
    base.update(kwargs)
    with pytest.raises(ValueError):
        OffsetConditioner(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("offset_idx", "num_offsets"),
    [
        (-1, 4),
        (4, 4),
        (5, 4),
        (0, 0),
        (0, -1),
        (True, 4),
        (0, True),
        (0.5, 4),
        (0, 4.0),
    ],
)
def test_forward_rejects_invalid_indices(offset_idx: object, num_offsets: object) -> None:
    """Spec 2.1: forward rejects bool/non-int indices, num_offsets < 1, out-of-range offset_idx."""
    cond = OffsetConditioner(offset_dim=16, d_cond=8, emb_dim=8)
    with pytest.raises(ValueError):
        cond(offset_idx, num_offsets)  # type: ignore[arg-type]


def test_gradient_flow_step0_cond_proj_and_o_norm() -> None:
    """Spec 2.1: step-0 loss on o_cond reaches cond_proj.weight; loss on o_norm reaches net/norm."""
    torch.manual_seed(29)
    cond = OffsetConditioner(offset_dim=16, d_cond=8, emb_dim=8)

    _, o_cond = cond(1, 4)
    o_cond.sum().backward()
    assert cond.cond_proj.weight.grad is not None
    assert cond.cond_proj.weight.grad.abs().sum().item() > 0.0

    cond.zero_grad()
    o_norm, _ = cond(1, 4)
    o_norm.sum().backward()
    for name, param in cond.net.named_parameters():
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, name
    for name, param in cond.norm.named_parameters():
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, name


def test_eval_no_grad_autocast_cache_does_not_leak_bf16_to_fp32() -> None:
    """Spec 2.11: eval+no_grad under CPU bf16 autocast then fp32 returns matching dtypes."""
    torch.manual_seed(31)
    cond = OffsetConditioner(offset_dim=16, d_cond=8, emb_dim=8)
    cond.eval()

    with torch.no_grad():
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            bf16_norm, bf16_cond = cond(0, 4)
            bf16_norm_2, bf16_cond_2 = cond(0, 4)
        fp32_norm, fp32_cond = cond(0, 4)
        fp32_norm_2, fp32_cond_2 = cond(0, 4)

    assert bf16_norm.dtype == torch.bfloat16
    assert bf16_cond.dtype == torch.bfloat16
    assert bf16_norm_2 is bf16_norm and bf16_cond_2 is bf16_cond
    assert fp32_norm.dtype == torch.float32
    assert fp32_cond.dtype == torch.float32
    assert fp32_norm is not bf16_norm and fp32_cond is not bf16_cond
    assert fp32_norm_2 is fp32_norm and fp32_cond_2 is fp32_cond
    assert len(cond._cache) == 2
