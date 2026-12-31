"""Unit tests for ChunkedKlDistillLoss."""

import pytest
import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives.chunked_kl_distill_loss import ChunkedKlDistillLoss
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss


def test_chunked_kl_distill_loss_registered_and_init_validation() -> None:
    """ChunkedKlDistillLoss is registered in LOSSES and validates init args."""
    assert "chunked_kl_distill_loss" in LOSSES
    assert LOSSES.get("chunked_kl_distill_loss") is ChunkedKlDistillLoss

    with pytest.raises(ValueError, match="kl_mode"):
        ChunkedKlDistillLoss(kl_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature"):
        ChunkedKlDistillLoss(temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        ChunkedKlDistillLoss(temperature=-1.0)
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkedKlDistillLoss(chunk_size=0)


def test_chunked_kl_distill_loss_forward_input_validation() -> None:
    """Rejects missing input pairs and mismatched shapes."""
    loss_fn = ChunkedKlDistillLoss()
    with pytest.raises(ValueError):
        loss_fn()
    with pytest.raises(ValueError):
        loss_fn(student_logits=torch.randn(2, 4, 8))
    with pytest.raises(ValueError):
        loss_fn(student_hidden=torch.randn(2, 4, 6), teacher_hidden=torch.randn(2, 4, 6))
    with pytest.raises(ValueError):
        loss_fn(student_logits=torch.randn(2, 4, 8), teacher_logits=torch.randn(2, 3, 8))
    with pytest.raises(ValueError):
        loss_fn(
            student_hidden=torch.randn(2, 4, 6),
            teacher_hidden=torch.randn(2, 3, 6),
            lm_head_weight=torch.randn(10, 6),
        )


def test_chunked_kl_distill_loss_zero_equal_positive_diff_and_masking() -> None:
    """Zero KL when equal, positive when different, and masks ignore_index / loss_mask."""
    torch.manual_seed(0)
    loss_fn = ChunkedKlDistillLoss(kl_mode="forward", temperature=1.0, chunk_size=3)
    logits = torch.randn(1, 5, 8)
    same = loss_fn(student_logits=logits, teacher_logits=logits.clone())
    assert torch.isclose(same["loss"], torch.tensor(0.0), atol=1e-6)
    assert same["per_token_loss"].shape == (1, 5)

    teacher = logits + 0.5 * torch.randn_like(logits)
    labels = torch.tensor([[1, -100, 2, 3, 4]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0]])
    out = loss_fn(student_logits=logits, teacher_logits=teacher, labels=labels, loss_mask=loss_mask)
    per_tok = out["per_token_loss"]
    assert float(out["loss"].item()) > 0.0
    assert per_tok[0, 1].item() == 0.0
    assert per_tok[0, 2].item() == 0.0
    expected = (per_tok[0, 0] + per_tok[0, 3] + per_tok[0, 4]) / 3.0
    assert torch.isclose(out["loss"], expected, atol=1e-6)


@pytest.mark.parametrize("chunk_size", [3, 5])
def test_chunked_kl_hidden_path_matches_depth_distill_loss(chunk_size: int) -> None:
    """Hidden-state chunked lm_head path matches full-logits DepthDistillLoss within 1e-5."""
    torch.manual_seed(7)
    s_hid = torch.randn(2, 7, 12)
    t_hid = torch.randn(2, 7, 12)
    weight = torch.randn(19, 12)
    labels = torch.tensor([[1, 2, -100, 4, 5, 6, 7], [0, 1, 2, 3, -100, 5, 6]])
    loss_mask = torch.ones((2, 7), dtype=torch.float32)
    loss_mask[0, 0] = 0.0

    ref = DepthDistillLoss(temperature=1.5)(
        F.linear(s_hid, weight), F.linear(t_hid, weight), labels=labels, loss_mask=loss_mask
    )
    got = ChunkedKlDistillLoss(kl_mode="forward", temperature=1.5, chunk_size=chunk_size)(
        student_hidden=s_hid,
        teacher_hidden=t_hid,
        lm_head_weight=weight,
        labels=labels,
        loss_mask=loss_mask,
    )
    assert torch.allclose(got["loss"], ref["loss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(got["per_token_loss"], ref["per_token_loss"], atol=1e-5, rtol=1e-5)


def test_chunked_kl_reverse_kl_matches_hand_computed() -> None:
    """Reverse KL matches (p_s * (log_p_s - log_p_t)).sum(-1) * T^2 for logits and hidden."""
    torch.manual_seed(11)
    temp = 2.0
    s_hid = torch.randn(2, 5, 8)
    t_hid = torch.randn(2, 5, 8)
    weight = torch.randn(13, 8)
    s_logits = F.linear(s_hid, weight)
    t_logits = F.linear(t_hid, weight)

    log_p_s = F.log_softmax(s_logits / temp, dim=-1)
    log_p_t = F.log_softmax(t_logits / temp, dim=-1)
    expected_per_tok = (log_p_s.exp() * (log_p_s - log_p_t)).sum(dim=-1) * (temp**2)

    loss_fn = ChunkedKlDistillLoss(kl_mode="reverse", temperature=temp, chunk_size=3)
    out_logits = loss_fn(student_logits=s_logits, teacher_logits=t_logits)
    out_hidden = loss_fn(student_hidden=s_hid, teacher_hidden=t_hid, lm_head_weight=weight)
    assert torch.allclose(out_logits["per_token_loss"], expected_per_tok, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_hidden["per_token_loss"], expected_per_tok, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_hidden["loss"], expected_per_tok.mean(), atol=1e-5, rtol=1e-5)


def test_chunked_kl_distill_loss_gradient_flow() -> None:
    """Student & attached lm_head receive grads; teacher & detached lm_head do not."""
    torch.manual_seed(3)
    loss_fn = ChunkedKlDistillLoss(kl_mode="forward", chunk_size=3)
    s_hid = torch.randn(2, 4, 6, requires_grad=True)
    t_hid = torch.randn(2, 4, 6, requires_grad=True)
    weight = torch.randn(10, 6, requires_grad=True)

    out = loss_fn(student_hidden=s_hid, teacher_hidden=t_hid, lm_head_weight=weight)
    out["loss"].backward()
    assert s_hid.grad is not None and s_hid.grad.abs().sum().item() > 0.0
    assert weight.grad is not None and weight.grad.abs().sum().item() > 0.0
    assert t_hid.grad is None

    s_hid2 = torch.randn(2, 4, 6, requires_grad=True)
    w_det = weight.detach()
    loss_fn(student_hidden=s_hid2, teacher_hidden=t_hid.detach(), lm_head_weight=w_det)[
        "loss"
    ].backward()
    assert s_hid2.grad is not None and s_hid2.grad.abs().sum().item() > 0.0
    assert w_det.grad is None
