"""Unit tests for GspoLoss sequence-level and token-sg objectives."""

import pytest
import torch

from helion.rl.algorithms.gspo_loss import GspoLoss

EXPECTED_KEYS = {
    "loss",
    "kl",
    "mean_reward",
    "seq_ratios",
    "clip_frac",
    "token_ratio_std",
    "seq_ratio_std",
}


def test_gspo_loss_exact_length_normalized_seq_ratio_and_keys() -> None:
    """seq_ratios matches length-normalized geometric mean (Zheng et al., 2025 Eq. 7)."""
    loss_fn = GspoLoss(clip_eps_low=3e-4, clip_eps_high=4e-4, kl_coeff=0.0)
    old_lp = torch.tensor(
        [[-1.0, -2.0, -3.0, -4.0], [-0.5, -1.5, -2.5, -3.5]], dtype=torch.float32
    )
    delta = torch.tensor(
        [[0.02, -0.01, 0.05, 9.0], [-0.04, 0.02, 0.0, 0.0]], dtype=torch.float32
    )
    log_probs = (old_lp + delta).requires_grad_(True)
    token_mask = torch.tensor(
        [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32
    )
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    out = loss_fn(log_probs, old_lp, rewards, token_mask=token_mask)
    assert set(out.keys()) == EXPECTED_KEYS

    expected_log_seq = ((log_probs - old_lp) * token_mask).sum(dim=-1) / token_mask.sum(
        dim=-1
    ).clamp_min(1.0)
    expected_seq_ratio = torch.exp(expected_log_seq.clamp(-10.0, 10.0))
    assert torch.allclose(out["seq_ratios"], expected_seq_ratio, atol=1e-6)
    assert out["mean_reward"].item() == pytest.approx(0.5)
    assert out["kl"].item() == pytest.approx(0.0)


def test_gspo_sequence_asymmetric_clipping_and_variance_reduction() -> None:
    """Sequence mode enforces asymmetric [1-3e-4, 1+4e-4] clipping and cuts ratio variance."""
    loss_fn = GspoLoss(
        clip_eps_low=3e-4, clip_eps_high=4e-4, kl_coeff=0.0, variant="sequence"
    )
    old_lp = torch.zeros(4, 6, dtype=torch.float32)
    # Positive/negative per-token jitter cancels at the sequence level.
    jitter = torch.tensor(
        [
            [0.30, -0.30, 0.25, -0.25, 0.15, -0.15],
            [-0.20, 0.20, -0.15, 0.15, -0.10, 0.10],
            [0.00035, 0.00035, 0.00035, 0.00035, 0.00035, 0.00035],
            [-0.00035, -0.00035, -0.00035, -0.00035, -0.00035, -0.00035],
        ],
        dtype=torch.float32,
    )
    log_probs = (old_lp + jitter).requires_grad_(True)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    out = loss_fn(log_probs, old_lp, rewards)
    assert out["token_ratio_std"].item() > out["seq_ratio_std"].item()

    # Row 2 has log_seq_ratio=+0.00035 -> seq_ratio ~ 1.00035006 <= 1 + 4e-4 (not clipped).
    # Row 3 has log_seq_ratio=-0.00035 -> seq_ratio ~ 0.99965006 < 1 - 3e-4 (clipped!).
    # Rows 0 and 1 have seq_ratio == 1.0 (not clipped).
    assert out["clip_frac"].item() == pytest.approx(0.25, abs=1e-5)


def test_gspo_token_sg_forward_equivalence_and_masked_gradients() -> None:
    """token_sg matches sequence forward ratio and routes gradients only to valid tokens."""
    old_lp = torch.tensor(
        [[-1.0, -1.2, -0.8, -1.5], [-0.9, -1.1, -1.3, -1.4]], dtype=torch.float32
    )
    delta = torch.tensor(
        [[0.0001, -0.00005, 0.00005, 0.5], [-0.0001, 0.00005, -0.5, 0.5]],
        dtype=torch.float32,
    )
    equal_mask = torch.tensor(
        [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=torch.float32
    )
    unequal_mask = torch.tensor(
        [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32
    )
    rewards = torch.tensor([2.0, 0.0], dtype=torch.float32)

    lp_seq = (old_lp + delta).detach().requires_grad_(True)
    lp_tok = (old_lp + delta).detach().requires_grad_(True)

    out_seq = GspoLoss(variant="sequence")(lp_seq, old_lp, rewards, token_mask=equal_mask)
    out_tok = GspoLoss(variant="token_sg")(lp_tok, old_lp, rewards, token_mask=equal_mask)

    assert torch.allclose(out_tok["seq_ratios"], out_seq["seq_ratios"], atol=1e-6)
    assert torch.allclose(out_tok["loss"], out_seq["loss"], atol=1e-6)

    # Unequal valid lengths weight per token in token_sg vs per sequence in sequence mode.
    lp_uneq = (old_lp + delta).detach().requires_grad_(True)
    out_uneq = GspoLoss(variant="token_sg")(lp_uneq, old_lp, rewards, token_mask=unequal_mask)
    assert float(out_uneq["loss"].item()) == pytest.approx(-0.2, abs=1e-3)

    out_uneq["loss"].backward()
    assert lp_uneq.grad is not None
    # Valid tokens receive non-zero gradients; masked tokens receive exactly zero.
    assert torch.all(lp_uneq.grad[unequal_mask == 1.0] != 0.0)
    assert torch.all(lp_uneq.grad[unequal_mask == 0.0] == 0.0)


def test_gspo_advantages_detached_and_identical_rewards_zero_loss() -> None:
    """Advantages are detached and identical rewards produce zero advantages and zero PG loss."""
    loss_fn = GspoLoss(kl_coeff=0.0, adv_eps=1e-6)
    rewards_req = torch.tensor([1.0, 3.0, 2.0, 4.0], requires_grad=True)
    adv = loss_fn.compute_advantages(rewards_req)
    assert not adv.requires_grad
    expected_adv = (rewards_req.detach() - rewards_req.detach().mean()) / (
        rewards_req.detach().std(unbiased=False) + 1e-6
    )
    assert torch.allclose(adv, expected_adv, atol=1e-5)

    same_rewards = torch.tensor([1.5, 1.5, 1.5, 1.5])
    zero_adv = loss_fn.compute_advantages(same_rewards)
    assert torch.allclose(zero_adv, torch.zeros_like(same_rewards))

    old_lp = torch.zeros(4, 5)
    log_probs = (old_lp + 0.01).requires_grad_(True)
    out = loss_fn(log_probs, old_lp, same_rewards)
    assert out["loss"].item() == pytest.approx(0.0, abs=1e-7)


def test_gspo_schulman_k3_kl_penalty() -> None:
    """KL is zero when disabled or ref_log_probs is None, and positive when shifted."""
    old_lp = torch.zeros(4, 5)
    log_probs = (old_lp + 0.1).requires_grad_(True)
    ref_lp = torch.zeros(4, 5)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])

    out_no_coeff = GspoLoss(kl_coeff=0.0)(log_probs, old_lp, rewards, ref_log_probs=ref_lp)
    assert out_no_coeff["kl"].item() == pytest.approx(0.0)

    out_no_ref = GspoLoss(kl_coeff=0.1)(log_probs, old_lp, rewards, ref_log_probs=None)
    assert out_no_ref["kl"].item() == pytest.approx(0.0)

    out_with_kl = GspoLoss(kl_coeff=0.1)(log_probs, old_lp, rewards, ref_log_probs=ref_lp)
    assert out_with_kl["kl"].item() > 0.0
    assert out_with_kl["loss"].item() > out_no_coeff["loss"].item()


@pytest.mark.parametrize("variant", ["sequence", "token_sg"])
def test_gspo_empty_token_mask_is_finite_with_zero_grad(variant: str) -> None:
    """All-zero mask for one or all sequences produces finite outputs and zero masked grads."""
    loss_fn = GspoLoss(kl_coeff=0.05, variant=variant)  # type: ignore[arg-type]
    old_lp = torch.zeros(2, 4)
    ref_lp = torch.full((2, 4), -0.2)
    rewards = torch.tensor([1.0, 0.0])

    # Case 1: one empty sequence, one active sequence.
    lp_partial = (old_lp + 0.05).requires_grad_(True)
    mask_partial = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    out_partial = loss_fn(
        lp_partial, old_lp, rewards, ref_log_probs=ref_lp, token_mask=mask_partial
    )
    for val in out_partial.values():
        assert torch.all(torch.isfinite(val))
    out_partial["loss"].backward()
    assert lp_partial.grad is not None
    assert torch.all(lp_partial.grad[mask_partial == 0.0] == 0.0)

    # Case 2: all sequences empty.
    lp_empty = (old_lp + 0.05).requires_grad_(True)
    mask_empty = torch.zeros(2, 4)
    out_empty = loss_fn(
        lp_empty, old_lp, rewards, ref_log_probs=ref_lp, token_mask=mask_empty
    )
    for val in out_empty.values():
        assert torch.all(torch.isfinite(val))
    out_empty["loss"].backward()
    assert lp_empty.grad is not None
    assert torch.all(lp_empty.grad == 0.0)


def test_gspo_loss_validation_errors_on_bad_shapes() -> None:
    """Mismatched or wrong-rank tensor inputs raise ValueError."""
    loss_fn = GspoLoss()
    lp = torch.zeros(4, 5)
    old_lp = torch.zeros(4, 5)
    rewards = torch.zeros(4)

    with pytest.raises(ValueError):
        loss_fn(torch.zeros(4, 5, 1), old_lp, rewards)

    with pytest.raises(ValueError):
        loss_fn(lp, old_lp, torch.zeros(4, 1))

    with pytest.raises(ValueError):
        loss_fn(lp, torch.zeros(4, 6), rewards)

    with pytest.raises(ValueError):
        loss_fn(lp, old_lp, torch.zeros(3))

    with pytest.raises(ValueError):
        loss_fn(lp, old_lp, rewards, ref_log_probs=torch.zeros(4, 6))

    with pytest.raises(ValueError):
        loss_fn(lp, old_lp, rewards, token_mask=torch.ones(4, 6))
