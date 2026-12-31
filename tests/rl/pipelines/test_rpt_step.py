"""Unit tests for RptStep."""

from __future__ import annotations

import torch
from torch import nn

from helion.rl.config.rpt_config import RptConfig
from helion.rl.pipelines.rpt_step import RptStep

EXPECTED_KEYS = {
    "rpt_loss",
    "rpt_accuracy",
    "rpt_prefix_match_rate",
    "rpt_boxed_parse_rate",
    "rpt_zero_var_group_frac",
    "rpt_response_len_mean",
    "rpt_kl",
    "rpt_active_groups",
    "rpt_skipped_step",
}


def _make_step(
    **cfg_kwargs: object,
) -> tuple[RptStep, nn.Linear]:
    torch.manual_seed(0)
    model = nn.Linear(4, 4, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cfg = RptConfig(**cfg_kwargs)
    return RptStep(cfg, model, optimizer), model


def test_run_step_2d_and_3d_updates_parameters() -> None:
    step_runner, model = _make_step(group_size=4, dynamic_sampling_start_step=500)
    before = model.weight.detach().clone()

    x = torch.randn(4, 4)
    log_probs = -torch.nn.functional.softplus(model(x))
    old_log_probs = log_probs.detach().clone()
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])

    metrics_2d = step_runner.run_step(
        step=0,
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        group_rewards=rewards,
    )
    assert set(metrics_2d.keys()) == EXPECTED_KEYS
    assert metrics_2d["rpt_skipped_step"] == 0.0
    assert not torch.equal(model.weight.detach(), before)

    # 3D (N, G, T) / 2D (N, G) input
    x3 = torch.randn(2, 4, 4)
    lp3 = -torch.nn.functional.softplus(model(x3))
    rewards3 = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    metrics_3d = step_runner.run_step(
        step=1,
        log_probs=lp3,
        old_log_probs=lp3.detach().clone(),
        group_rewards=rewards3,
    )
    assert set(metrics_3d.keys()) == EXPECTED_KEYS
    assert metrics_3d["rpt_skipped_step"] == 0.0
    assert metrics_3d["rpt_active_groups"] == 2.0


def test_all_zero_variance_skips_optimizer_step() -> None:
    step_runner, model = _make_step(
        group_size=4,
        dynamic_sampling_enabled=True,
        dynamic_sampling_start_step=500,
    )
    before = model.weight.detach().clone()

    x = torch.randn(2, 4, 4)
    log_probs = -torch.nn.functional.softplus(model(x))
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])

    metrics = step_runner.run_step(
        step=500,
        log_probs=log_probs,
        old_log_probs=log_probs.detach().clone(),
        group_rewards=rewards,
    )
    assert metrics["rpt_skipped_step"] == 1.0
    assert metrics["rpt_active_groups"] == 0.0
    assert torch.equal(model.weight.detach(), before)


def test_entropy_bonus_decreases_loss() -> None:
    step_zero, model_zero = _make_step(group_size=4, entropy_coeff=0.0)
    step_pos, model_pos = _make_step(group_size=4, entropy_coeff=0.5)
    model_pos.load_state_dict(model_zero.state_dict())

    torch.manual_seed(7)
    x = torch.randn(4, 4)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    entropies = torch.full((4, 4), 1.2)

    lp0 = -torch.nn.functional.softplus(model_zero(x))
    m0 = step_zero.run_step(
        step=0,
        log_probs=lp0,
        old_log_probs=lp0.detach().clone(),
        group_rewards=rewards,
        entropies=entropies,
    )

    lp1 = -torch.nn.functional.softplus(model_pos(x))
    m1 = step_pos.run_step(
        step=0,
        log_probs=lp1,
        old_log_probs=lp1.detach().clone(),
        group_rewards=rewards,
        entropies=entropies,
    )
    assert m1["rpt_loss"] < m0["rpt_loss"]


def test_kl_penalty_reports_non_negative_kl() -> None:
    step_runner, model = _make_step(group_size=4, kl_coeff=0.1)
    x = torch.randn(4, 4)
    log_probs = -torch.nn.functional.softplus(model(x))
    ref_log_probs = log_probs.detach() - 0.3
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])

    metrics = step_runner.run_step(
        step=0,
        log_probs=log_probs,
        old_log_probs=log_probs.detach().clone(),
        group_rewards=rewards,
        ref_log_probs=ref_log_probs,
    )
    assert metrics["rpt_kl"] >= 0.0
