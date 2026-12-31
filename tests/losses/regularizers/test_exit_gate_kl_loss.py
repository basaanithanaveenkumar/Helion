"""Unit tests for ExitGateKlLoss."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.regularizers.exit_gate_kl_loss import ExitGateKlLoss


def test_registered_in_losses() -> None:
    """ExitGateKlLoss is registered under 'exit_gate_kl_loss'."""
    assert LOSSES.get("exit_gate_kl_loss") is ExitGateKlLoss


def test_port_specs() -> None:
    """Declares expected input_ports and output_ports."""
    in_names = [p.name for p in ExitGateKlLoss.input_ports]
    out_names = [p.name for p in ExitGateKlLoss.output_ports]
    assert in_names == ["exit_probs", "loss_mask"]
    assert out_names == ["loss", "raw_kl", "exit_entropy", "expected_loops"]


def test_uniform_prior_kl_and_beta_scaling() -> None:
    """Uniform exit_probs yield ~0 KL; peaked probs yield >0 KL; loss == beta * raw_kl."""
    loss_fn = ExitGateKlLoss(beta=0.25, prior_type="uniform")
    uniform = torch.full((2, 3, 4), 0.25)
    out_u = loss_fn(uniform)
    assert torch.allclose(out_u["raw_kl"], torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(out_u["loss"], torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(out_u["expected_loops"], torch.tensor(2.5), atol=1e-5)

    peaked = torch.tensor([[[0.7, 0.1, 0.1, 0.1]]])
    out_p = loss_fn(peaked)
    assert out_p["raw_kl"].item() > 0.0
    assert torch.allclose(out_p["loss"], 0.25 * out_p["raw_kl"], atol=1e-6)


def test_geometric_prior_zero_kl_when_matching() -> None:
    """Truncated geometric exit_probs produce ~0 KL under geometric prior."""
    p = 0.3
    k = 4
    weights = torch.tensor([p * ((1.0 - p) ** i) for i in range(k)], dtype=torch.float32)
    prior = weights / weights.sum()
    exit_probs = prior.view(1, 1, k).expand(2, 3, k).clone()

    loss_fn = ExitGateKlLoss(beta=0.15, prior_type="geometric", prior_p=p)
    out = loss_fn(exit_probs)
    assert torch.allclose(out["raw_kl"], torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(out["loss"], torch.tensor(0.0), atol=1e-5)


def test_one_hot_exit_probs_no_nan_or_inf_in_forward_and_backward() -> None:
    """Exact one-hot exit_probs (with 0.0 entries) have finite outputs and gradients."""
    logits = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], requires_grad=True)
    # Construct exact one-hot with gradient path through logits
    one_hot = torch.zeros_like(logits)
    one_hot[..., 0] = 1.0
    exit_probs = one_hot + (logits - logits.detach())

    loss_fn = ExitGateKlLoss(beta=0.2, prior_type="uniform")
    out = loss_fn(exit_probs)
    for key, val in out.items():
        assert torch.isfinite(val).all(), f"Non-finite value for {key}: {val}"

    out["loss"].backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_loss_mask_excludes_masked_tokens() -> None:
    """Masked tokens are excluded from raw_kl, exit_entropy, and expected_loops."""
    loss_fn = ExitGateKlLoss(beta=0.5, prior_type="uniform")
    # Token 0 is uniform (KL ~ 0, expected_loops = 2.5); Token 1 is peaked at loop 4
    exit_probs = torch.tensor([[[0.25, 0.25, 0.25, 0.25], [0.01, 0.01, 0.01, 0.97]]])
    mask = torch.tensor([[1.0, 0.0]])

    out = loss_fn(exit_probs, loss_mask=mask)
    assert torch.allclose(out["raw_kl"], torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(out["expected_loops"], torch.tensor(2.5), atol=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta": -0.1},
        {"beta": True},
        {"prior_type": "gaussian"},
        {"prior_p": 0.0},
        {"prior_p": 1.0},
        {"prior_p": False},
        {"eps": 0.0},
        {"eps": -1e-6},
        {"eps": True},
    ],
)
def test_invalid_init_raises_value_error(kwargs: dict[str, object]) -> None:
    """Invalid beta, prior_type, prior_p, eps, or bools raise ValueError."""
    with pytest.raises(ValueError):
        ExitGateKlLoss(**kwargs)  # type: ignore[arg-type]
