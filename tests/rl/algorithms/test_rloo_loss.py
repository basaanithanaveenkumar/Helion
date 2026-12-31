"""Unit tests for RlooLoss leave-one-out baselines, shapes, normalization, KL, and gradients."""

import pytest
import torch

from helion.rl.algorithms.rloo_loss import RlooLoss


def test_hand_worked_leave_one_out_baseline_and_advantages() -> None:
    """Exact leave-one-out baseline and advantage for rewards=[1, 2, 3, 4]."""
    loss_fn = RlooLoss(group_size=4, kl_coeff=0.0)
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)

    advantages, baselines = loss_fn.compute_advantages(rewards)

    expected_b = torch.tensor([[3.0, 8.0 / 3.0, 7.0 / 3.0, 2.0]])
    expected_a = torch.tensor([[-2.0, -2.0 / 3.0, 2.0 / 3.0, 2.0]])
    assert torch.allclose(baselines, expected_b, atol=1e-6)
    assert torch.allclose(advantages, expected_a, atol=1e-6)
    assert torch.isclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)
    assert not advantages.requires_grad


def test_group_size_less_than_two_raises() -> None:
    """group_size < 2 raises ValueError."""
    with pytest.raises(ValueError):
        RlooLoss(group_size=1)
    with pytest.raises(ValueError):
        RlooLoss(group_size=0)


def test_three_input_shapes_produce_matching_loss() -> None:
    """(G, T), flat (B*G, T), and explicit 3D (B, G, T) inputs all work consistently."""
    torch.manual_seed(7)
    loss_fn = RlooLoss(group_size=4, kl_coeff=0.0)

    # Single group: (G, T) with (G,) rewards
    lp_single = torch.randn(4, 5)
    r_single = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out_single = loss_fn(log_probs=lp_single, rewards=r_single)
    assert torch.isfinite(out_single["loss"])

    # Flat (B*G, T) vs explicit 3D (B, G, T)
    lp_3d = torch.randn(2, 4, 5)
    r_2d = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5]])
    out_3d = loss_fn(log_probs=lp_3d, rewards=r_2d)
    out_flat = loss_fn(log_probs=lp_3d.reshape(8, 5), rewards=r_2d.reshape(8))
    assert torch.allclose(out_3d["loss"], out_flat["loss"], atol=1e-6)


def test_normalize_by_len_false_vs_true() -> None:
    """normalize_by_len=False sums token log_probs while True averages over valid tokens."""
    # 1 group of G=2, T=4, with 2 valid tokens per sequence
    log_probs = torch.tensor([[-1.0, -1.0, -5.0, -5.0], [-2.0, -2.0, -5.0, -5.0]])
    token_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    rewards = torch.tensor([2.0, 0.0])  # b=[0, 2], A=[2, -2]

    # Sum over valid tokens: seq0 = -2.0, seq1 = -4.0
    # -A * sum_lp = [-2 * (-2), -(-2) * (-4)] = [4.0, -8.0] -> mean = -2.0
    loss_sum = RlooLoss(group_size=2, kl_coeff=0.0, normalize_by_len=False)
    out_sum = loss_sum(log_probs=log_probs, rewards=rewards, token_mask=token_mask)
    assert torch.isclose(out_sum["loss"], torch.tensor(-2.0), atol=1e-6)

    # Mean over valid tokens (len=2): half of sum => mean = -1.0
    loss_avg = RlooLoss(group_size=2, kl_coeff=0.0, normalize_by_len=True)
    out_avg = loss_avg(log_probs=log_probs, rewards=rewards, token_mask=token_mask)
    assert torch.isclose(out_avg["loss"], torch.tensor(-1.0), atol=1e-6)


def test_optional_kl_penalty() -> None:
    """Optional ref_log_probs adds kl_coeff * mean(log_probs - ref_log_probs); None gives kl=0."""
    log_probs = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    ref_log_probs = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    rewards = torch.tensor([1.0, 1.0])  # zero advantages -> pure KL term

    loss_fn = RlooLoss(group_size=2, kl_coeff=0.1)
    out_no_ref = loss_fn(log_probs=log_probs, rewards=rewards)
    assert torch.isclose(out_no_ref["kl"], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(out_no_ref["loss"], torch.tensor(0.0), atol=1e-6)

    out_with_ref = loss_fn(
        log_probs=log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
    )
    assert torch.isclose(out_with_ref["kl"], torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(out_with_ref["loss"], torch.tensor(0.05), atol=1e-6)


def test_forward_output_keys_finite_and_backward_grads() -> None:
    """Forward returns exact keys, finite loss, and gradients flow to log_probs."""
    torch.manual_seed(3)
    log_probs = torch.randn(4, 6, requires_grad=True)
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ref_log_probs = torch.randn(4, 6)

    loss_fn = RlooLoss(group_size=4, kl_coeff=0.02)
    out = loss_fn(log_probs=log_probs, rewards=rewards, ref_log_probs=ref_log_probs)

    assert set(out.keys()) == {"loss", "kl", "mean_reward", "baseline_mean", "advantage_std"}
    assert torch.isfinite(out["loss"])

    out["loss"].backward()
    assert log_probs.grad is not None
    assert torch.isfinite(log_probs.grad).all()
    assert log_probs.grad.abs().sum().item() > 0.0


def test_mismatched_shapes_or_indivisible_batch_raises() -> None:
    """Mismatched shapes or flat batch not divisible by group_size raises ValueError."""
    loss_fn = RlooLoss(group_size=4)

    # Flat batch size 5 not divisible by group_size=4
    with pytest.raises(ValueError):
        loss_fn(log_probs=torch.zeros(5, 3), rewards=torch.zeros(5))

    # Mismatched rewards length
    with pytest.raises(ValueError):
        loss_fn(log_probs=torch.zeros(4, 3), rewards=torch.zeros(3))

    # 3D group dimension mismatch
    with pytest.raises(ValueError):
        loss_fn(log_probs=torch.zeros(2, 3, 5), rewards=torch.zeros(2, 3))
