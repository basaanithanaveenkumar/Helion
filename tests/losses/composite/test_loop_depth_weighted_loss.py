"""Unit tests for LoopDepthWeightedLoss composite loss combinator."""

import math

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.composite.loop_depth_weighted_loss import LoopDepthWeightedLoss


def test_registry_and_ports() -> None:
    """Requirement: Registered in LOSSES under 'loop_depth_weighted_loss' with ports."""
    assert LOSSES.get("loop_depth_weighted_loss") is LoopDepthWeightedLoss
    in_names = tuple(p.name for p in LoopDepthWeightedLoss.input_ports)
    out_names = tuple(p.name for p in LoopDepthWeightedLoss.output_ports)
    assert in_names == ("losses", "loop_depths")
    assert out_names == ("loss", "weights", "mean_weight")


def test_init_rejects_invalid_arguments() -> None:
    """Requirement: __init__ validates mode, finite bounds, and custom_weights."""
    with pytest.raises(ValueError):
        LoopDepthWeightedLoss(mode="unknown")
    for kwargs in (
        {"base_weight": 0.0},
        {"base_weight": math.nan},
        {"step_increment": -0.1},
        {"step_increment": math.inf},
        {"max_bonus": -0.1},
        {"max_bonus": math.nan},
        {"mode": "custom_map", "custom_weights": None},
        {"mode": "custom_map", "custom_weights": {}},
        {"mode": "custom_map", "custom_weights": {0: 1.0}},
        {"mode": "custom_map", "custom_weights": {1: 0.0}},
    ):
        with pytest.raises(ValueError):
            LoopDepthWeightedLoss(**kwargs)  # type: ignore[arg-type]


def test_weight_for_k_all_four_modes() -> None:
    """Requirement: Exact weighting formulas for proportional, linear_offset, endpoint, custom."""
    prop = LoopDepthWeightedLoss(mode="proportional", base_weight=1.0, step_increment=0.10)
    for k, expected in ((1, 1.0), (2, 1.2), (4, 1.4), (6, 1.6), (8, 1.8)):
        assert prop.weight_for_k(k) == pytest.approx(expected)

    lin = LoopDepthWeightedLoss(mode="linear_offset", base_weight=1.0, step_increment=0.10)
    for k, expected in ((1, 1.0), (2, 1.1), (4, 1.3), (6, 1.5), (8, 1.7)):
        assert lin.weight_for_k(k) == pytest.approx(expected)

    end = LoopDepthWeightedLoss(mode="endpoint", base_weight=1.0, max_bonus=0.80)
    assert end.weight_for_k(1, k_max=8) == pytest.approx(1.0)
    assert end.weight_for_k(8, k_max=8) == pytest.approx(1.8)
    assert end.weight_for_k(1, k_max=1) == pytest.approx(1.0)

    cmap = LoopDepthWeightedLoss(mode="custom_map", custom_weights={1: 1.0, 4: 1.5})
    assert cmap.weight_for_k(1) == pytest.approx(1.0)
    assert cmap.weight_for_k(4) == pytest.approx(1.5)
    with pytest.raises(KeyError):
        cmap.weight_for_k(8)


def test_weight_for_k_validation_errors() -> None:
    """Requirement: weight_for_k rejects k < 1, bool k, and invalid endpoint k_max."""
    prop = LoopDepthWeightedLoss(mode="proportional")
    with pytest.raises(ValueError):
        prop.weight_for_k(0)
    with pytest.raises(ValueError):
        prop.weight_for_k(True)

    end = LoopDepthWeightedLoss(mode="endpoint")
    with pytest.raises(ValueError):
        end.weight_for_k(2, k_max=None)
    with pytest.raises(ValueError):
        end.weight_for_k(1, k_max=0)
    with pytest.raises(ValueError):
        end.weight_for_k(5, k_max=4)


def test_compute_weights_endpoint_inference_and_normalization() -> None:
    """Requirement: Endpoint infers k_max; normalize_across_step supports sample_weights."""
    end = LoopDepthWeightedLoss(mode="endpoint", base_weight=1.0, max_bonus=0.80)
    inferred = end.compute_weights([1, 8])
    assert inferred == pytest.approx([1.0, 1.8])

    norm = LoopDepthWeightedLoss(mode="proportional", normalize_across_step=True)
    unweighted = norm.compute_weights([1, 4, 8])
    assert sum(unweighted) / len(unweighted) == pytest.approx(1.0)

    sw = [3.0, 1.0]
    weighted = norm.compute_weights([1, 8], sample_weights=sw)
    weighted_mean = sum(s * w for s, w in zip(sw, weighted, strict=True)) / sum(sw)
    assert weighted_mean == pytest.approx(1.0)


def test_compute_weights_validation_errors() -> None:
    """Requirement: compute_weights rejects empty, bad sample_weights, and missing custom k."""
    loss_fn = LoopDepthWeightedLoss(mode="proportional", normalize_across_step=True)
    with pytest.raises(ValueError):
        loss_fn.compute_weights([])
    with pytest.raises(ValueError):
        loss_fn.compute_weights([1, 2], sample_weights=[1.0])
    with pytest.raises(ValueError):
        loss_fn.compute_weights([1, 2], sample_weights=[-1.0, 2.0])
    with pytest.raises(ValueError):
        loss_fn.compute_weights([1, 2], sample_weights=[0.0, 0.0])

    cmap = LoopDepthWeightedLoss(mode="custom_map", custom_weights={1: 1.0})
    with pytest.raises(KeyError):
        cmap.compute_weights([1, 4])


def test_forward_output_shapes_dtypes_and_grad_ratio() -> None:
    """Requirement: forward returns float32 dict and scales k=8 vs k=1 grad by 1.8x."""
    loss_fn = LoopDepthWeightedLoss(
        mode="proportional",
        base_weight=1.0,
        step_increment=0.10,
        normalize_across_step=False,
    )
    losses = torch.tensor([2.0, 2.0], dtype=torch.float32, requires_grad=True)
    depths = torch.tensor([1, 8], dtype=torch.int64)
    out = loss_fn(losses, depths)

    assert set(out.keys()) == {"loss", "weights", "mean_weight"}
    assert out["loss"].shape == () and out["loss"].dtype == torch.float32
    assert out["weights"].shape == (2,) and out["weights"].dtype == torch.float32
    assert out["mean_weight"].shape == () and out["mean_weight"].dtype == torch.float32
    expected = (losses.detach().float() * out["weights"]).mean()
    assert out["loss"].item() == pytest.approx(expected.item())

    out["loss"].backward()
    assert losses.grad is not None
    assert (losses.grad[1] / losses.grad[0]).item() == pytest.approx(1.8)


def test_forward_validation_errors() -> None:
    """Requirement: forward rejects non-1D, empty, mismatched lengths, and missing custom k."""
    loss_fn = LoopDepthWeightedLoss(mode="proportional")
    with pytest.raises(ValueError):
        loss_fn(torch.ones((2, 2)), torch.ones((2,), dtype=torch.int64))
    with pytest.raises(ValueError):
        loss_fn(torch.ones((2,)), torch.ones((2, 1), dtype=torch.int64))
    with pytest.raises(ValueError):
        loss_fn(torch.empty((0,)), torch.empty((0,), dtype=torch.int64))
    with pytest.raises(ValueError):
        loss_fn(torch.ones((2,)), torch.ones((3,), dtype=torch.int64))

    cmap = LoopDepthWeightedLoss(mode="custom_map", custom_weights={1: 1.0})
    with pytest.raises(KeyError):
        cmap(torch.ones((2,)), torch.tensor([1, 4], dtype=torch.int64))
