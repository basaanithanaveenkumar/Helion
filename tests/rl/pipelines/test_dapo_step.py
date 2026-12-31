"""Unit tests for DapoStep end-to-end single-step pipeline."""

import pytest
import torch
import torch.nn as nn

from helion.rl.config.dapo_config import DapoConfig
from helion.rl.pipelines.dapo_step import DapoStep

EXPECTED_KEYS = {
    "dapo_loss",
    "dapo_mean_reward",
    "dapo_kl",
    "dapo_clip_low_frac",
    "dapo_clip_high_frac",
    "dapo_zero_var_frac",
    "dapo_overlong_penalty_mean",
    "dapo_kept_groups",
    "dapo_skipped_step",
}


def test_normal_update_step_modifies_params() -> None:
    """A step with non-zero-variance groups updates model parameters."""
    torch.manual_seed(42)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = DapoConfig(
        group_size=4,
        overlong_max_len=100,
        overlong_buffer_len=20,
        dynamic_sampling=True,
    )
    step = DapoStep(config=config, model=model, optimizer=optimizer)

    before = [p.detach().clone() for p in model.parameters()]
    inputs = torch.randn(2, 4, 4)
    log_probs = model(inputs)  # (N=2, G=4, T=5)
    old_log_probs = log_probs.detach() + 0.05
    rewards = torch.tensor([[0.0, 1.0, 0.5, 0.2], [1.0, 1.0, 1.0, 1.0]])
    lengths = torch.tensor([[50, 80, 90, 110], [40, 40, 40, 40]])

    metrics = step.run_step(log_probs, old_log_probs, rewards, lengths)

    assert set(metrics.keys()) == EXPECTED_KEYS
    assert metrics["dapo_skipped_step"] == pytest.approx(0.0)
    assert metrics["dapo_kept_groups"] == pytest.approx(1.0)
    assert metrics["dapo_zero_var_frac"] == pytest.approx(0.5)
    assert any(
        not torch.allclose(p, b) for p, b in zip(model.parameters(), before, strict=True)
    )


def test_all_zero_variance_skips_safely() -> None:
    """When dynamic sampling drops all groups, parameters do not change."""
    torch.manual_seed(7)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = DapoConfig(
        group_size=4,
        overlong_max_len=100,
        overlong_buffer_len=20,
        dynamic_sampling=True,
    )
    step = DapoStep(config=config, model=model, optimizer=optimizer)

    before = [p.detach().clone() for p in model.parameters()]
    inputs = torch.randn(2, 4, 4)
    log_probs = model(inputs)
    old_log_probs = log_probs.detach()
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    lengths = torch.full((2, 4), 50)

    metrics = step.run_step(log_probs, old_log_probs, rewards, lengths)

    assert set(metrics.keys()) == EXPECTED_KEYS
    assert metrics["dapo_skipped_step"] == pytest.approx(1.0)
    assert metrics["dapo_kept_groups"] == pytest.approx(0.0)
    assert metrics["dapo_zero_var_frac"] == pytest.approx(1.0)
    for p, b in zip(model.parameters(), before, strict=True):
        assert torch.allclose(p, b)


def test_dynamic_sampling_disabled_keeps_all_groups() -> None:
    """When dynamic_sampling=False, all groups are kept and the step runs."""
    torch.manual_seed(13)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = DapoConfig(
        group_size=4,
        overlong_max_len=100,
        overlong_buffer_len=20,
        dynamic_sampling=False,
    )
    step = DapoStep(config=config, model=model, optimizer=optimizer)

    inputs = torch.randn(2, 4, 4)
    log_probs = model(inputs)
    old_log_probs = log_probs.detach()
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    lengths = torch.full((2, 4), 50)

    metrics = step.run_step(log_probs, old_log_probs, rewards, lengths)

    assert metrics["dapo_skipped_step"] == pytest.approx(0.0)
    assert metrics["dapo_kept_groups"] == pytest.approx(2.0)


def test_ref_log_probs_and_token_mask_passthrough() -> None:
    """Optional ref_log_probs and token_mask flow cleanly through DapoStep."""
    torch.manual_seed(19)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    config = DapoConfig(
        group_size=4,
        kl_coeff=0.1,
        overlong_max_len=100,
        overlong_buffer_len=20,
    )
    step = DapoStep(config=config, model=model, optimizer=optimizer)
    log_probs = model(torch.randn(2, 4, 4))
    old_lp = log_probs.detach()
    ref_lp = old_lp - 0.25
    rewards = torch.tensor([[0.0, 1.0, 0.5, 0.2], [1.0, 1.0, 1.0, 1.0]])
    lengths = torch.full((2, 4), 50)
    mask = torch.ones(2, 4, 5)

    metrics = step.run_step(
        log_probs, old_lp, rewards, lengths, ref_log_probs=ref_lp, token_mask=mask
    )
    assert metrics["dapo_skipped_step"] == pytest.approx(0.0)
    assert metrics["dapo_kl"] > 0.0


def test_shape_mismatch_raises_even_on_zero_variance_batch() -> None:
    """Shape mismatches fail loudly even when dynamic sampling would drop all groups."""
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    config = DapoConfig(group_size=4, overlong_max_len=100, overlong_buffer_len=20)
    step = DapoStep(config=config, model=model, optimizer=optimizer)
    with pytest.raises(ValueError):
        step.run_step(
            torch.zeros(2, 4, 5),
            torch.zeros(2, 4, 6),
            torch.ones(2, 4),
            torch.full((2, 4), 50),
        )
