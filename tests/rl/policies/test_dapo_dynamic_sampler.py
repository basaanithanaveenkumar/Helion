"""Unit tests for DapoDynamicSampler."""

import pytest
import torch

from helion.rl.policies.dapo_dynamic_sampler import DapoDynamicSampler


def test_negative_eps_raises() -> None:
    """Negative eps is rejected."""
    with pytest.raises(ValueError):
        DapoDynamicSampler(eps=-1e-6)


def test_mixed_groups_filtering() -> None:
    """Mixed groups keep non-zero-variance rows and count all-pass/all-fail drops."""
    sampler = DapoDynamicSampler(eps=1e-6)
    rewards = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],  # kept (spread 1.0)
            [1.0, 1.0, 1.0, 1.0],  # dropped all-pass (> 0)
            [0.0, 0.0, 0.0, 0.0],  # dropped all-fail (<= 0)
            [-1.0, -1.0, -1.0, -1.0],  # dropped all-fail (<= 0)
            [0.2, 0.8, 0.5, 0.1],  # kept (spread 0.7)
        ]
    )

    out = sampler.filter_groups(rewards)
    kept = out["kept_indices"]
    assert isinstance(kept, torch.Tensor)
    assert kept.dtype == torch.long
    assert kept.ndim == 1
    assert torch.equal(kept, torch.tensor([0, 4], dtype=torch.long))
    assert out["dropped_all_pass"] == 1
    assert out["dropped_all_fail"] == 2
    assert out["zero_var_frac"] == pytest.approx(3.0 / 5.0)


def test_all_dropped_edge_case() -> None:
    """When all groups have zero variance, kept_indices is empty and zero_var_frac is 1.0."""
    sampler = DapoDynamicSampler(eps=1e-6)
    rewards = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])

    out = sampler.filter_groups(rewards)
    kept = out["kept_indices"]
    assert isinstance(kept, torch.Tensor)
    assert kept.dtype == torch.long
    assert kept.numel() == 0
    assert out["dropped_all_pass"] == 1
    assert out["dropped_all_fail"] == 1
    assert out["zero_var_frac"] == pytest.approx(1.0)


def test_all_kept_groups() -> None:
    """When every group has variance > eps, nothing is dropped."""
    sampler = DapoDynamicSampler(eps=1e-6)
    rewards = torch.tensor([[0.0, 1.0], [-0.5, 0.5]])

    out = sampler.filter_groups(rewards)
    kept = out["kept_indices"]
    assert isinstance(kept, torch.Tensor)
    assert torch.equal(kept, torch.tensor([0, 1], dtype=torch.long))
    assert out["dropped_all_pass"] == 0
    assert out["dropped_all_fail"] == 0
    assert out["zero_var_frac"] == pytest.approx(0.0)


@pytest.mark.parametrize("shape", [(4,), (2, 3, 4)])
def test_wrong_ndim_raises(shape: tuple[int, ...]) -> None:
    """Non-2D reward tensors raise ValueError."""
    sampler = DapoDynamicSampler()
    with pytest.raises(ValueError):
        sampler.filter_groups(torch.zeros(shape))


def test_empty_batch_returns_zero_drops() -> None:
    """Empty (0, G) batch returns empty kept_indices and zero stats."""
    out = DapoDynamicSampler().filter_groups(torch.empty(0, 4))
    kept = out["kept_indices"]
    assert isinstance(kept, torch.Tensor)
    assert kept.numel() == 0
    assert out["dropped_all_pass"] == 0
    assert out["dropped_all_fail"] == 0
    assert out["zero_var_frac"] == pytest.approx(0.0)
