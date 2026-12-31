"""Unit tests for ReinforcePpStep pipeline dispatching REINFORCE++ and RLOO."""

import pytest
import torch
import torch.nn as nn

from helion.rl.config.reinforce_pp_config import ReinforcePpConfig
from helion.rl.pipelines.reinforce_pp_step import ReinforcePpStep

EXPECTED_TELEMETRY_KEYS = {
    "reinforce_loss",
    "reinforce_kl",
    "reinforce_mean_reward",
    "reinforce_adv_std",
    "reinforce_clip_frac",
    "reinforce_mode",
}


def test_reinforce_pp_step_updates_model_and_emits_telemetry() -> None:
    """mode='reinforce_pp' runs one step, updates parameters, and emits expected telemetry."""
    torch.manual_seed(11)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = ReinforcePpConfig(mode="reinforce_pp", grad_clip_norm=0.5, kl_coeff=0.01)
    step = ReinforcePpStep(config=config, model=model, optimizer=optimizer)

    before_weight = model.weight.detach().clone()
    x = torch.randn(4, 4)
    log_probs = torch.log_softmax(model(x), dim=-1)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = torch.log_softmax(torch.randn(4, 5), dim=-1)
    rewards = torch.tensor([1.0, 2.0, -1.0, 0.5])

    telemetry = step.run_step(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
    )

    assert set(telemetry.keys()) == EXPECTED_TELEMETRY_KEYS
    assert telemetry["reinforce_mode"] == "reinforce_pp"
    assert not torch.allclose(model.weight.detach(), before_weight)


def test_rloo_step_updates_model_with_none_old_log_probs() -> None:
    """mode='rloo' runs one step with old_log_probs=None, updates params, clip_frac == 0.0."""
    torch.manual_seed(12)
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = ReinforcePpConfig(mode="rloo", group_size=4, kl_coeff=0.01)
    step = ReinforcePpStep(config=config, model=model, optimizer=optimizer)

    before_weight = model.weight.detach().clone()
    x = torch.randn(4, 4)
    log_probs = torch.log_softmax(model(x), dim=-1)
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])

    telemetry = step.run_step(
        log_probs=log_probs,
        old_log_probs=None,
        rewards=rewards,
    )

    assert set(telemetry.keys()) == EXPECTED_TELEMETRY_KEYS
    assert telemetry["reinforce_mode"] == "rloo"
    assert telemetry["reinforce_clip_frac"] == pytest.approx(0.0)
    assert not torch.allclose(model.weight.detach(), before_weight)


def test_reinforce_pp_mode_without_old_log_probs_raises() -> None:
    """mode='reinforce_pp' with old_log_probs=None raises ValueError."""
    model = nn.Linear(4, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = ReinforcePpConfig(mode="reinforce_pp")
    step = ReinforcePpStep(config=config, model=model, optimizer=optimizer)

    log_probs = torch.log_softmax(model(torch.randn(4, 4)), dim=-1)
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(ValueError):
        step.run_step(log_probs=log_probs, old_log_probs=None, rewards=rewards)
