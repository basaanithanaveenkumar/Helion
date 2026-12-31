"""Unit tests for GspoStep single-step optimization pipeline."""

import math
from typing import Literal

import pytest
import torch
import torch.nn as nn

from helion.rl.config.gspo_config import GspoConfig
from helion.rl.pipelines.gspo_step import GspoStep

EXPECTED_TELEMETRY_KEYS = {
    "gspo_loss",
    "gspo_seq_ratio_mean",
    "gspo_seq_ratio_std",
    "gspo_token_ratio_std",
    "gspo_clip_frac",
    "gspo_mean_reward",
    "gspo_kl",
}


def _build_tiny_policy(seed: int = 0) -> tuple[nn.Module, torch.Tensor]:
    """Create a deterministic tiny linear policy and input features."""
    torch.manual_seed(seed)
    model = nn.Linear(4, 6)
    features = torch.randn(4, 6, 4)
    return model, features


@pytest.mark.parametrize("variant", ["sequence", "token_sg"])
@pytest.mark.parametrize("grad_clip_norm", [0.0, 0.5])
def test_gspo_step_updates_parameters_and_returns_finite_floats(
    variant: Literal["sequence", "token_sg"],
    grad_clip_norm: float,
) -> None:
    """run_step updates policy weights and returns finite float telemetry keys."""
    model, features = _build_tiny_policy(seed=7)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = GspoConfig(
        group_size=4,
        variant=variant,
        grad_clip_norm=grad_clip_norm,
        kl_coeff=0.05,
    )
    step = GspoStep(config=config, model=model, optimizer=optimizer)

    before_weight = model.weight.detach().clone()

    logits = model(features)
    log_probs = torch.log_softmax(logits, dim=-1)[..., 0]  # (4, 6)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = old_log_probs - 0.05
    token_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    rewards = torch.tensor([1.0, 0.0, 2.0, -1.0], dtype=torch.float32)

    telemetry = step.run_step(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
        token_mask=token_mask,
    )

    assert set(telemetry.keys()) == EXPECTED_TELEMETRY_KEYS
    for key, value in telemetry.items():
        assert isinstance(value, float), f"{key} must be a Python float"
        assert math.isfinite(value), f"{key} must be finite"

    assert not torch.allclose(model.weight.detach(), before_weight)
    assert telemetry["gspo_kl"] > 0.0
    assert telemetry["gspo_mean_reward"] == pytest.approx(0.5)
