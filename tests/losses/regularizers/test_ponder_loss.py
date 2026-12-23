"""Unit tests for PonderLoss truncated-geometric KL regularizer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES
from helion.losses.regularizers.ponder_loss import PonderLoss


def _hand_geometric_prior(num_steps: int, prior_p: float) -> torch.Tensor:
    """Compute normalized truncated geometric prior over 1..num_steps."""
    steps = torch.arange(num_steps, dtype=torch.float32)
    raw = prior_p * ((1.0 - prior_p) ** steps)
    return raw / raw.sum()


def test_ponder_loss_registry_and_port_contracts() -> None:
    """PonderLoss is registered in LOSSES under 'ponder_loss' and declares ports."""
    assert "ponder_loss" in LOSSES
    assert LOSSES.get("ponder_loss") is PonderLoss
    loss_fn = LOSSES.build({"type": "ponder_loss"})
    assert isinstance(loss_fn, PonderLoss)
    assert loss_fn.input_ports == (
        PortSpec("halting_probs", ("B", "T", "K"), "floating"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    assert loss_fn.output_ports == (
        PortSpec("loss", (), "floating"),
        PortSpec("raw_kl", (), "floating"),
        PortSpec("expected_loops", (), "floating"),
    )


def test_matching_truncated_geometric_prior_gives_zero_kl_and_loss() -> None:
    """When halting_probs equals the truncated geometric prior, raw_kl and loss are ~0.0."""
    prior = _hand_geometric_prior(num_steps=4, prior_p=0.25)
    halting_probs = prior.view(1, 1, 4).expand(2, 3, 4).clone()
    reg = PonderLoss(prior_p=0.25, coeff=0.05)

    res = reg(halting_probs)
    assert set(res.keys()) == {"loss", "raw_kl", "expected_loops"}
    # Identical distributions have KL = 0 up to fp32 log precision (~1e-6).
    torch.testing.assert_close(res["raw_kl"], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res["loss"], torch.tensor(0.0), atol=1e-7, rtol=1e-7)
    expected_depth = (prior * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum()
    torch.testing.assert_close(res["expected_loops"], expected_depth, atol=1e-6, rtol=1e-6)


def test_uniform_distribution_positive_kl_zero_coeff_and_grad_flow() -> None:
    """Uniform halting_probs yields exact positive raw_kl; coeff=0.0 zeroes only scaled loss."""
    prior = _hand_geometric_prior(num_steps=4, prior_p=0.2)
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    uniform_probs = logits.softmax(dim=-1)

    expected_kl = (0.25 * (torch.log(torch.tensor(0.25)) - prior.log())).sum()
    res_active = PonderLoss(prior_p=0.2, coeff=0.1)(uniform_probs)
    assert res_active["raw_kl"].item() > 0.0
    torch.testing.assert_close(res_active["raw_kl"], expected_kl, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res_active["loss"], 0.1 * expected_kl, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        res_active["expected_loops"], torch.tensor(2.5), atol=1e-6, rtol=1e-6
    )
    res_active["loss"].backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0.0

    res_zero = PonderLoss(prior_p=0.2, coeff=0.0)(uniform_probs.detach())
    assert res_zero["loss"].item() == 0.0
    torch.testing.assert_close(res_zero["raw_kl"], expected_kl, atol=1e-6, rtol=1e-6)


def test_loss_mask_excludes_ignored_tokens_and_handles_empty_mask() -> None:
    """loss_mask masks out ignored tokens cleanly without NaNs even on all-zero masks."""
    prior = _hand_geometric_prior(num_steps=4, prior_p=0.3)
    # Token 0 matches prior (KL = 0); Token 1 concentrates mass on step 4 (high KL).
    sharp = torch.tensor([0.0, 0.0, 0.0, 1.0])
    probs = torch.stack([prior, sharp], dim=0).unsqueeze(0)  # (1, 2, 4)
    reg = PonderLoss(prior_p=0.3, coeff=0.5)

    keep_first = reg(probs, loss_mask=torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(keep_first["raw_kl"], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
    exp_prior_loops = (prior * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum()
    torch.testing.assert_close(
        keep_first["expected_loops"], exp_prior_loops, atol=1e-6, rtol=1e-6
    )

    keep_second = reg(probs, loss_mask=torch.tensor([[0.0, 1.0]]))
    # Clamping 0 entries to eps=1e-8 affects sum by O(1e-7), so 1e-5 checks exact token-1 KL.
    torch.testing.assert_close(keep_second["raw_kl"], -prior[3].log(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        keep_second["expected_loops"], torch.tensor(4.0), atol=1e-5, rtol=1e-5
    )

    empty_mask = reg(probs, loss_mask=torch.zeros(1, 2))
    assert empty_mask["loss"].item() == 0.0 and torch.isfinite(empty_mask["raw_kl"])


@pytest.mark.parametrize(
    ("prior_p", "coeff"),
    [(0.0, 0.01), (1.0, 0.01), (-0.2, 0.01), (1.5, 0.01), (0.2, -0.001)],
)
def test_invalid_prior_p_or_negative_coeff_raises_value_error(
    prior_p: float, coeff: float
) -> None:
    """prior_p outside (0, 1) or coeff < 0 raises ValueError."""
    with pytest.raises(ValueError):
        PonderLoss(prior_p=prior_p, coeff=coeff)
