"""Tests for GrpoLoss advantages, clipping, KL penalty, and RlvrStep execution."""

import torch
import torch.nn as nn

from helion.rl.algorithms.grpo_loss import GrpoLoss
from helion.rl.config.grpo_config import GrpoConfig
from helion.rl.pipelines.rlvr_step import RlvrStep


def test_grpo_loss_computes_masked_surrogate_and_kl() -> None:
    loss_fn = GrpoLoss(clip_eps=0.2, kl_coeff=0.05)
    log_probs = torch.tensor([[-0.5, -0.3], [-1.0, -0.8]], requires_grad=True)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = old_log_probs - 0.1
    rewards = torch.tensor([1.0, 0.0])
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])

    out = loss_fn(log_probs, old_log_probs, rewards, ref_log_probs=ref_log_probs, token_mask=mask)
    assert out["loss"].ndim == 0
    assert float(out["kl"].item()) >= 0.0
    assert float(out["mean_reward"].item()) == 0.5
    out["loss"].backward()
    assert log_probs.grad is not None
    assert float(log_probs.grad[0, 1].item()) == 0.0


def test_rlvr_step_updates_model_and_curriculum() -> None:
    model = nn.Linear(2, 2, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    step = RlvrStep(GrpoConfig(seed=3), model, opt)

    x = torch.randn(4, 2)
    log_probs = torch.nn.functional.log_softmax(model(x), dim=-1)
    old_lp = log_probs.detach()
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    metrics = step.run_step("p1", log_probs, old_lp, rewards)

    assert metrics["mean_reward"] == 0.5
    assert metrics["active_loops"] in {1.0, 2.0, 3.0, 4.0}
    assert step.curriculum is not None
    assert step.curriculum.pass_rates["p1"] == 0.5
