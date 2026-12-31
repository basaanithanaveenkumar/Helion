"""Unit tests for OpdAdvantageLoss (reverse_kl_advantage, gkd_jsd, forward_kl)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from helion.rl.algorithms.opd_advantage_loss import OpdAdvantageLoss


def test_reverse_kl_advantage_exact_math_and_gradient_flow() -> None:
    """Verify exact reverse-KL advantage, loss, and student-only gradient flow."""
    s_lp = torch.tensor([[-1.0, -2.0], [-0.5, -1.5]], requires_grad=True)
    t_lp = torch.tensor([[-0.5, -1.0], [-1.5, -0.5]], requires_grad=True)

    loss_fn = OpdAdvantageLoss(mode="reverse_kl_advantage", use_clipping=False)
    out = loss_fn(student_log_probs=s_lp, teacher_log_probs=t_lp)

    expected_adv = t_lp.detach() - s_lp.detach()
    expected_loss = (-expected_adv * s_lp).mean()
    expected_mean_adv = expected_adv.mean()

    assert torch.allclose(out["loss"], expected_loss, atol=1e-6)
    assert torch.allclose(out["mean_advantage"], expected_mean_adv, atol=1e-6)
    assert torch.allclose(out["reverse_kl"], -expected_mean_adv, atol=1e-6)

    out["loss"].backward()
    assert s_lp.grad is not None
    assert torch.allclose(s_lp.grad, -expected_adv / s_lp.numel(), atol=1e-6)
    assert t_lp.grad is None


def test_reverse_kl_advantage_ppo_clipping_activates_on_large_ratio() -> None:
    """When use_clipping=True and old_log_probs is given, large ratios are clipped."""
    s_lp = torch.tensor([[-0.1, -0.1]], requires_grad=True)
    old_lp = torch.tensor([[-2.0, -2.0]])
    t_lp = torch.tensor([[-0.01, -0.01]])

    unclipped = OpdAdvantageLoss(mode="reverse_kl_advantage", use_clipping=False)
    clipped = OpdAdvantageLoss(mode="reverse_kl_advantage", clip_eps=0.2, use_clipping=True)

    out_clipped = clipped(
        student_log_probs=s_lp,
        teacher_log_probs=t_lp,
        old_log_probs=old_lp,
    )
    out_unclipped = unclipped(
        student_log_probs=s_lp,
        teacher_log_probs=t_lp,
    )

    adv = t_lp.detach() - s_lp.detach()
    ratio = torch.exp(s_lp - old_lp.detach())
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * adv
    expected_clipped_loss = -torch.minimum(surr1, surr2).mean()

    assert torch.allclose(out_clipped["loss"], expected_clipped_loss, atol=1e-6)
    assert not torch.allclose(out_clipped["loss"], out_unclipped["loss"])

    with pytest.raises(ValueError, match="old_log_probs"):
        clipped(student_log_probs=s_lp, teacher_log_probs=t_lp)


def test_gkd_jsd_exact_math_identity_and_temperature() -> None:
    """Verify exact JSD_beta(p_T || p_S), zero when identical, and temperature scaling."""
    torch.manual_seed(0)
    s_logits = torch.randn(2, 3, 5, requires_grad=True)
    t_logits = torch.randn(2, 3, 5)
    beta = 0.3
    temp = 2.0

    loss_fn = OpdAdvantageLoss(mode="gkd_jsd", jsd_beta=beta, temperature=temp)
    out = loss_fn(student_logits=s_logits, teacher_logits=t_logits)

    p_t = F.softmax(t_logits / temp, dim=-1)
    p_s = F.softmax(s_logits / temp, dim=-1)
    log_p_t = F.log_softmax(t_logits / temp, dim=-1)
    log_p_s = F.log_softmax(s_logits / temp, dim=-1)
    m = beta * p_t + (1.0 - beta) * p_s
    log_m = torch.log(m.clamp_min(1e-12))
    kl_t_m = (p_t * (log_p_t - log_m)).sum(dim=-1)
    kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
    expected_jsd = (beta * kl_t_m + (1.0 - beta) * kl_s_m).mean()

    assert torch.allclose(out["loss"], expected_jsd, atol=1e-5)
    assert torch.allclose(out["jsd"], expected_jsd, atol=1e-5)

    out_same = loss_fn(student_logits=t_logits.clone(), teacher_logits=t_logits)
    assert torch.allclose(out_same["loss"], torch.tensor(0.0), atol=1e-6)


def test_gkd_jsd_numerical_stability_extreme_logits() -> None:
    """Extreme logits (-1000, 1000) produce finite forward loss and finite backward grads."""
    s_logits = torch.tensor([[[-1000.0, 1000.0, 0.0]]], requires_grad=True)
    t_logits = torch.tensor([[[1000.0, -1000.0, 0.0]]])

    loss_fn = OpdAdvantageLoss(mode="gkd_jsd", jsd_beta=0.5, temperature=1.0)
    out = loss_fn(student_logits=s_logits, teacher_logits=t_logits)

    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["jsd"])
    out["loss"].backward()
    assert s_logits.grad is not None
    assert torch.isfinite(s_logits.grad).all()


def test_forward_kl_exact_math_identity_and_extreme_logits() -> None:
    """Verify exact forward KL(p_T || p_S), zero when identical, and extreme-logit stability."""
    torch.manual_seed(1)
    s_logits = torch.randn(2, 4, 6, requires_grad=True)
    t_logits = torch.randn(2, 4, 6)

    loss_fn = OpdAdvantageLoss(mode="forward_kl", temperature=1.5)
    out = loss_fn(student_logits=s_logits, teacher_logits=t_logits)

    p_t = F.softmax(t_logits / 1.5, dim=-1)
    log_p_t = F.log_softmax(t_logits / 1.5, dim=-1)
    log_p_s = F.log_softmax(s_logits / 1.5, dim=-1)
    expected_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean()

    assert torch.allclose(out["loss"], expected_kl, atol=1e-5)
    assert torch.allclose(out["forward_kl"], expected_kl, atol=1e-5)

    out_same = loss_fn(student_logits=t_logits.clone(), teacher_logits=t_logits)
    assert torch.allclose(out_same["loss"], torch.tensor(0.0), atol=1e-6)

    extreme_s = torch.tensor([[[-1000.0, 1000.0, 0.0]]], requires_grad=True)
    extreme_t = torch.tensor([[[1000.0, -1000.0, 0.0]]])
    out_ext = loss_fn(student_logits=extreme_s, teacher_logits=extreme_t)
    assert torch.isfinite(out_ext["loss"])
    out_ext["loss"].backward()
    assert extreme_s.grad is not None
    assert torch.isfinite(extreme_s.grad).all()


def test_token_mask_ignores_masked_tokens_and_handles_all_zero() -> None:
    """Masked tokens are excluded; an all-zero mask returns finite 0.0."""
    s_lp = torch.tensor([[-1.0, -100.0]], requires_grad=True)
    t_lp = torch.tensor([[-0.5, -0.1]])
    mask = torch.tensor([[1.0, 0.0]])

    loss_fn = OpdAdvantageLoss(mode="reverse_kl_advantage")
    out = loss_fn(student_log_probs=s_lp, teacher_log_probs=t_lp, token_mask=mask)

    expected_adv = torch.tensor(0.5)
    expected_loss = -expected_adv * (-1.0)
    assert torch.allclose(out["loss"], expected_loss, atol=1e-6)
    assert torch.allclose(out["mean_advantage"], expected_adv, atol=1e-6)

    zero_mask = torch.zeros_like(mask)
    out_zero = loss_fn(student_log_probs=s_lp, teacher_log_probs=t_lp, token_mask=zero_mask)
    assert torch.isfinite(out_zero["loss"])
    assert out_zero["loss"].item() == pytest.approx(0.0)


def test_missing_inputs_or_shape_mismatch_raises_value_error() -> None:
    """Missing required tensors or mismatched shapes raise ValueError."""
    rkl = OpdAdvantageLoss(mode="reverse_kl_advantage")
    with pytest.raises(ValueError):
        rkl(student_log_probs=torch.zeros(2, 3), teacher_log_probs=None)
    with pytest.raises(ValueError):
        rkl(student_log_probs=torch.zeros(2, 3), teacher_log_probs=torch.zeros(2, 4))

    jsd = OpdAdvantageLoss(mode="gkd_jsd")
    with pytest.raises(ValueError):
        jsd(student_logits=None, teacher_logits=torch.zeros(2, 3, 5))
    with pytest.raises(ValueError):
        jsd(student_logits=torch.zeros(2, 3, 5), teacher_logits=torch.zeros(2, 3, 6))

    fkl = OpdAdvantageLoss(mode="forward_kl")
    with pytest.raises(ValueError):
        fkl(student_logits=torch.zeros(2, 3, 5), teacher_logits=None)
