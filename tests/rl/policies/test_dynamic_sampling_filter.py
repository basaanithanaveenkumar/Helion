"""Unit tests for DynamicSamplingFilter."""

from __future__ import annotations

import pytest
import torch

from helion.rl.policies.dynamic_sampling_filter import DynamicSamplingFilter


def test_inactive_before_start_step() -> None:
    filt = DynamicSamplingFilter(enabled=True, start_step=500, variance_eps=1e-8)
    rewards = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    res = filt.filter_groups(rewards, step=499)

    assert res["is_active"] is False
    assert res["kept_indices"] == [0, 1]


def test_active_at_or_after_start_step_filters_zero_variance_groups() -> None:
    filt = DynamicSamplingFilter(enabled=True, start_step=500, variance_eps=1e-8)
    rewards = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.2, 0.8, 0.2, 0.2],
        ]
    )
    res = filt.filter_groups(rewards, step=500)

    assert res["is_active"] is True
    assert res["kept_indices"] == [1, 3]
    assert res["zero_var_group_frac"] == pytest.approx(0.5)


def test_accepts_list_of_1d_tensors() -> None:
    filt = DynamicSamplingFilter(enabled=True, start_step=10, variance_eps=1e-8)
    groups = [
        torch.tensor([0.5, 0.5, 0.5]),
        torch.tensor([0.0, 1.0, 0.0]),
    ]
    res = filt.filter_groups(groups, step=10)

    assert res["is_active"] is True
    assert res["kept_indices"] == [1]
    assert res["zero_var_group_frac"] == pytest.approx(0.5)


def test_disabled_filter_always_inactive() -> None:
    filt = DynamicSamplingFilter(enabled=False, start_step=0, variance_eps=1e-8)
    rewards = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    res = filt.filter_groups(rewards, step=1000)

    assert res["is_active"] is False
    assert res["kept_indices"] == [0, 1]


def test_all_zero_variance_groups_returns_empty_kept_indices() -> None:
    filt = DynamicSamplingFilter(enabled=True, start_step=500, variance_eps=1e-8)
    rewards = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    res = filt.filter_groups(rewards, step=500)

    assert res["is_active"] is True
    assert res["kept_indices"] == []
    assert res["zero_var_group_frac"] == pytest.approx(1.0)
