"""Unit tests for AgenticRlStep single-step optimization orchestrator."""

import torch
import torch.nn as nn

from helion.rl.config.agentic_rl_config import AgenticRlConfig
from helion.rl.pipelines.agentic_rl_step import AgenticRlStep


def test_run_step_updates_parameters_and_returns_telemetry() -> None:
    """Requirement: One step updates optimizer params and returns all agentic_* telemetry keys."""
    torch.manual_seed(0)
    cfg = AgenticRlConfig(group_size=2, max_turns=4, kl_coeff=0.05, grad_clip_norm=0.5)
    model = nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    step = AgenticRlStep(config=cfg, model=model, optimizer=optimizer)

    weight_before = model.weight.detach().clone()

    # Build differentiable log_probs from the tiny linear policy.
    inputs = torch.randn(2, 5, 4)
    logits = model(inputs)
    log_probs_all = torch.log_softmax(logits, dim=-1)
    actions = torch.randint(0, 3, (2, 5, 1))
    log_probs = log_probs_all.gather(-1, actions).squeeze(-1)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = old_log_probs - 0.1
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    loss_mask = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )
    rollout_stats = [
        {"num_turns": 2, "tool_calls": 1, "obs_masked_frac": 0.4, "reward": 1.0},
        {"num_turns": 3, "tool_calls": 2, "obs_masked_frac": 0.2, "reward": 0.0},
    ]

    metrics = step.run_step(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        loss_mask=loss_mask,
        ref_log_probs=ref_log_probs,
        rollout_stats=rollout_stats,
    )

    expected_keys = {
        "agentic_loss",
        "agentic_success_rate",
        "agentic_turns_mean",
        "agentic_obs_masked_frac",
        "agentic_tool_call_rate",
        "agentic_kl",
    }
    assert expected_keys.issubset(set(metrics.keys()))
    assert all(isinstance(metrics[k], float) for k in expected_keys)
    assert not torch.equal(model.weight.detach(), weight_before)


def test_run_step_without_optional_rollout_stats() -> None:
    """Requirement: run_step works cleanly when rollout_stats and ref_log_probs are None."""
    torch.manual_seed(1)
    cfg = AgenticRlConfig(group_size=2, max_turns=4, kl_coeff=0.0, grad_clip_norm=1.0)
    model = nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    step = AgenticRlStep(config=cfg, model=model, optimizer=optimizer)

    inputs = torch.randn(2, 4, 4)
    log_probs = torch.log_softmax(model(inputs), dim=-1)[..., 0]
    old_log_probs = log_probs.detach().clone()
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    loss_mask = torch.ones((2, 4), dtype=torch.float32)

    metrics = step.run_step(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        loss_mask=loss_mask,
    )
    assert "agentic_loss" in metrics
    assert "agentic_kl" in metrics
