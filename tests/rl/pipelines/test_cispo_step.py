"""Unit tests for CispoStep single-step pipeline."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.rl.config.cispo_config import CispoConfig
from helion.rl.pipelines.cispo_step import CispoStep

EXPECTED_KEYS = {
    "cispo_loss",
    "cispo_kl",
    "cispo_mean_reward",
    "cispo_clipped_token_frac",
    "cispo_exploration_grad_alive_frac",
    "cispo_mean_ratio",
}


def _make_tiny_policy_and_batch(
    seed: int = 0,
) -> tuple[nn.Linear, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a tiny deterministic CPU linear policy and synthetic rollout batch."""
    torch.manual_seed(seed)
    model = nn.Linear(4, 6)
    hidden = torch.randn(4, 3, 4)
    targets = torch.randint(0, 6, (4, 3))
    rewards = torch.tensor([1.0, 0.5, 0.0, -0.5], dtype=torch.float32)
    return model, hidden, targets, rewards


def _token_log_probs(model: nn.Module, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute per-token log-probabilities from a tiny policy head."""
    logits = model(hidden)
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def test_cispo_step_updates_parameters_and_returns_all_six_scalar_floats() -> None:
    """CispoStep executes one optimization step, updates weights, and returns 6 floats."""
    model, hidden, targets, rewards = _make_tiny_policy_and_batch(seed=1)
    before = model.weight.detach().clone()

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cfg = CispoConfig(group_size=4, clip_eps_low=1.0, clip_eps_high=0.28, grad_clip_norm=1.0)
    step = CispoStep(config=cfg, model=model, optimizer=optimizer)

    log_probs = _token_log_probs(model, hidden, targets)
    old_log_probs = log_probs.detach().clone()
    metrics = step.run_step(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)

    assert set(metrics.keys()) == EXPECTED_KEYS
    for key, value in metrics.items():
        assert isinstance(value, float), f"Expected float for {key}, got {type(value)}"
        assert math.isfinite(value), f"Expected finite float for {key}, got {value}"

    assert not torch.allclose(model.weight.detach(), before)


def test_cispo_step_supports_zero_and_positive_grad_clip_norm() -> None:
    """CispoStep runs cleanly both with grad_clip_norm=0.0 (disabled) and > 0.0."""
    for grad_clip_norm in (0.0, 0.5):
        model, hidden, targets, rewards = _make_tiny_policy_and_batch(seed=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        cfg = CispoConfig(group_size=4, grad_clip_norm=grad_clip_norm)
        step = CispoStep(config=cfg, model=model, optimizer=optimizer)

        log_probs = _token_log_probs(model, hidden, targets)
        old_log_probs = log_probs.detach().clone()
        metrics = step.run_step(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)
        assert set(metrics.keys()) == EXPECTED_KEYS


def test_cispo_step_supports_ref_log_probs_and_token_mask() -> None:
    """CispoStep forwards ref_log_probs and token_mask to CispoLoss."""
    model, hidden, targets, rewards = _make_tiny_policy_and_batch(seed=3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    cfg = CispoConfig(group_size=4, kl_coeff=0.02, grad_clip_norm=1.0)
    step = CispoStep(config=cfg, model=model, optimizer=optimizer)

    log_probs = _token_log_probs(model, hidden, targets)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = (log_probs.detach() - 0.1).clone()
    token_mask = torch.tensor(
        [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )

    metrics = step.run_step(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
        token_mask=token_mask,
    )
    assert set(metrics.keys()) == EXPECTED_KEYS
    assert metrics["cispo_kl"] > 0.0
