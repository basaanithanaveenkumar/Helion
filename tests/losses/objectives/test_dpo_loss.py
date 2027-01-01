"""Unit tests for Helion's DpoLoss objective, sequence log-probs, and diagnostics."""

import math

import pytest
import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives import DpoLoss as ObjectivesDpoLoss
from helion.losses.objectives.dpo_loss import DpoLoss
from helion.rl import DpoLoss as RlDpoLoss


def test_dpo_loss_registry_and_exports() -> None:
    """DpoLoss is registered under 'dpo_loss' and re-exported from objectives and rl."""
    assert LOSSES.get("dpo_loss") is DpoLoss
    assert ObjectivesDpoLoss is DpoLoss
    assert RlDpoLoss is DpoLoss


def test_sequence_log_probs_causal_shift_masking_and_averaging() -> None:
    """Verify exact causal shift, -100 masking, summed/averaged log-probs, and counts."""
    torch.manual_seed(0)
    # Shape: (B=2, T=4, V=5)
    logits = torch.tensor(
        [
            [
                [0.2, 0.5, -0.1, 0.0, 0.3],  # predicts labels[0, 1] = -100 (masked)
                [1.0, 0.0, -1.0, 0.5, 0.2],  # predicts labels[0, 2] = 0
                [-0.5, 0.8, 0.1, 0.2, -0.3],  # predicts labels[0, 3] = 1
                [0.0, 0.0, 0.0, 0.0, 0.0],  # unused final position
            ],
            [
                [0.1, 0.2, 0.3, 0.4, 0.5],  # predicts labels[1, 1] = 2
                [0.5, -0.5, 0.2, 0.1, 0.0],  # predicts labels[1, 2] = -100 (masked)
                [0.3, 0.3, 0.3, 0.3, 0.3],  # predicts labels[1, 3] = -100 (masked)
                [1.0, 2.0, 3.0, 4.0, 5.0],  # unused final position
            ],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor(
        [
            [-100, -100, 0, 1],
            [-100, 2, -100, -100],
        ],
        dtype=torch.long,
    )

    log_p = F.log_softmax(logits[:, :-1, :], dim=-1)
    expected_sum_0 = log_p[0, 1, 0] + log_p[0, 2, 1]
    expected_sum_1 = log_p[1, 0, 2]
    expected_sum = torch.stack([expected_sum_0, expected_sum_1])
    expected_counts = torch.tensor([2.0, 1.0])
    expected_avg = expected_sum / expected_counts

    seq_sum, counts_sum = DpoLoss.sequence_log_probs(logits, labels, average_log_prob=False)
    seq_avg, counts_avg = DpoLoss.sequence_log_probs(logits, labels, average_log_prob=True)

    assert torch.allclose(counts_sum, expected_counts, atol=1e-6)
    assert torch.allclose(counts_avg, expected_counts, atol=1e-6)
    assert torch.allclose(seq_sum, expected_sum, atol=1e-6)
    assert torch.allclose(seq_avg, expected_avg, atol=1e-6)


def test_sequence_log_probs_invalid_shapes_raise() -> None:
    """Bad rank or mismatched (B, T) shapes raise ValueError."""
    logits = torch.zeros(2, 4, 5)
    labels = torch.zeros(2, 4, dtype=torch.long)

    with pytest.raises(ValueError, match="Expected logits"):
        DpoLoss.sequence_log_probs(logits[0], labels)
    with pytest.raises(ValueError, match="Expected logits"):
        DpoLoss.sequence_log_probs(logits, labels.unsqueeze(-1))
    with pytest.raises(ValueError, match="Shape mismatch"):
        DpoLoss.sequence_log_probs(logits, torch.zeros(2, 3, dtype=torch.long))


def test_dpo_loss_sigmoid_length_normalized_and_label_smoothing() -> None:
    """Hand-worked exact math for sigmoid, length_normalized, and label_smoothing."""
    pol_c = torch.tensor([-1.0, -2.0])
    pol_r = torch.tensor([-2.5, -1.5])
    ref_c = torch.tensor([-1.2, -2.2])
    ref_r = torch.tensor([-2.0, -1.8])
    beta = 0.2
    margin = (pol_c - pol_r) - (ref_c - ref_r)

    # Sigmoid (eps = 0)
    loss_sig = DpoLoss(beta=beta, loss_type="sigmoid")
    out_sig = loss_sig(pol_c, pol_r, ref_c, ref_r)
    expected_sig = (-F.logsigmoid(beta * margin)).mean()
    assert torch.allclose(out_sig["loss"], expected_sig, atol=1e-6)
    assert torch.allclose(out_sig["dpo_loss"], expected_sig, atol=1e-6)

    # Length-normalized uses the same sigmoid formula on averaged log-probs
    loss_ln = DpoLoss(beta=beta, loss_type="length_normalized")
    out_ln = loss_ln(pol_c, pol_r, ref_c, ref_r)
    assert torch.allclose(out_ln["loss"], expected_sig, atol=1e-6)

    # Label smoothing > 0
    eps = 0.1
    loss_ls = DpoLoss(beta=beta, loss_type="sigmoid", label_smoothing=eps)
    out_ls = loss_ls(pol_c, pol_r, ref_c, ref_r)
    expected_ls = (
        (1.0 - eps) * (-F.logsigmoid(beta * margin))
        + eps * (-F.logsigmoid(-beta * margin))
    ).mean()
    assert torch.allclose(out_ls["loss"], expected_ls, atol=1e-6)


def test_dpo_loss_ipo_sft_anchor_and_reference_free() -> None:
    """Verify exact IPO loss, SFT NLL anchor weighting, and reference_free=True."""
    pol_c = torch.tensor([-1.0, -1.5])
    pol_r = torch.tensor([-2.0, -1.0])
    ref_c = torch.tensor([-1.1, -1.6])
    ref_r = torch.tensor([-1.9, -1.2])
    chosen_nll = torch.tensor([0.8, 1.2])
    beta = 0.25

    # IPO
    margin = (pol_c - pol_r) - (ref_c - ref_r)
    expected_ipo = (margin - 1.0 / (2.0 * beta)).pow(2).mean()
    out_ipo = DpoLoss(beta=beta, loss_type="ipo")(pol_c, pol_r, ref_c, ref_r)
    assert torch.allclose(out_ipo["loss"], expected_ipo, atol=1e-6)

    # SFT NLL anchor
    sft_weight = 0.5
    out_sft = DpoLoss(beta=beta, loss_type="sigmoid", sft_loss_weight=sft_weight)(
        pol_c, pol_r, ref_c, ref_r, chosen_avg_nll=chosen_nll
    )
    expected_dpo = (-F.logsigmoid(beta * margin)).mean()
    expected_sft = chosen_nll.mean()
    assert torch.allclose(out_sft["sft_nll"], expected_sft, atol=1e-6)
    assert torch.allclose(out_sft["loss"], expected_dpo + sft_weight * expected_sft, atol=1e-6)

    # Reference-free (ref = 0)
    out_rf = DpoLoss(beta=beta, reference_free=True)(pol_c, pol_r)
    expected_rf = (-F.logsigmoid(beta * (pol_c - pol_r))).mean()
    assert torch.allclose(out_rf["loss"], expected_rf, atol=1e-6)
    assert math.isclose(out_rf["chosen_reward"].item(), (beta * pol_c).mean().item(), rel_tol=1e-6)


def test_dpo_loss_gradients_and_detached_diagnostics() -> None:
    """Gradients flow to policy log-probs while reward diagnostics are detached."""
    pol_c = torch.tensor([-1.0, -2.0], requires_grad=True)
    pol_r = torch.tensor([-2.5, -1.5], requires_grad=True)
    ref_c = torch.tensor([-1.2, -2.2])
    ref_r = torch.tensor([-2.0, -1.8])

    out = DpoLoss(beta=0.1)(pol_c, pol_r, ref_c, ref_r)

    for key in ("chosen_reward", "rejected_reward", "reward_margin", "reward_accuracy"):
        assert not out[key].requires_grad

    out["loss"].backward()
    assert pol_c.grad is not None and torch.all(torch.isfinite(pol_c.grad))
    assert pol_r.grad is not None and torch.all(torch.isfinite(pol_r.grad))
    assert torch.all(pol_c.grad < 0.0)
    assert torch.all(pol_r.grad > 0.0)


def test_dpo_loss_invalid_args_and_missing_ref_raise() -> None:
    """Invalid constructor hyperparameters and missing ref log-probs raise ValueError."""
    with pytest.raises(ValueError, match="beta"):
        DpoLoss(beta=0.0)
    with pytest.raises(ValueError, match="loss_type"):
        DpoLoss(loss_type="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="label_smoothing"):
        DpoLoss(label_smoothing=0.5)
    with pytest.raises(ValueError, match="sft_loss_weight"):
        DpoLoss(sft_loss_weight=-0.1)

    loss_fn = DpoLoss(beta=0.1, reference_free=False)
    pol = torch.tensor([-1.0, -2.0])
    with pytest.raises(ValueError, match="ref_chosen_logps"):
        loss_fn(pol, pol)
