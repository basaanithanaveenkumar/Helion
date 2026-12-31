"""Unit tests for LatentNoiseExplorer."""

import math

import pytest
import torch

from helion.rl.policies.latent_noise_explorer import LatentNoiseExplorer


def test_sample_shape_and_identity() -> None:
    """sample(h) returns (perturbed, noise) of shape (G, B, T, D) with perturbed == h + noise."""
    torch.manual_seed(0)
    explorer = LatentNoiseExplorer(group_size=4, noise_std=0.1, seed=7)
    hidden = torch.randn(2, 3, 5)

    perturbed, noise = explorer.sample(hidden)
    assert perturbed.shape == (4, 2, 3, 5)
    assert noise.shape == (4, 2, 3, 5)
    assert torch.allclose(perturbed, hidden.unsqueeze(0) + noise, atol=1e-6)


def test_sample_deterministic_for_same_seed() -> None:
    """Two explorers with identical seed produce identical samples."""
    hidden = torch.zeros(2, 3, 4)
    exp_a = LatentNoiseExplorer(group_size=3, noise_std=0.2, seed=99)
    exp_b = LatentNoiseExplorer(group_size=3, noise_std=0.2, seed=99)

    p_a, n_a = exp_a.sample(hidden)
    p_b, n_b = exp_b.sample(hidden)
    assert torch.equal(p_a, p_b)
    assert torch.equal(n_a, n_b)


def test_log_prob_formula_maximum_and_grad() -> None:
    """log_prob matches isotropic Gaussian formula, peaks at mean, and backpropagates to mean."""
    std = 0.25
    d = 6
    explorer = LatentNoiseExplorer(group_size=3, noise_std=std, seed=11)
    mean = torch.randn(2, 4, d, requires_grad=True)
    perturbed = mean.detach().unsqueeze(0) + torch.randn(3, 2, 4, d) * std

    lp = explorer.log_prob(perturbed, mean, std=std)
    assert lp.shape == (3, 2, 4)

    # Manual isotropic Gaussian log-density summed over D
    diff = perturbed - mean.unsqueeze(0)
    expected = -0.5 * ((diff / std) ** 2).sum(dim=-1) - d * math.log(std * math.sqrt(2.0 * math.pi))
    assert torch.allclose(lp, expected, atol=1e-5)

    # Maximal at perturbed == mean
    lp_at_mean = explorer.log_prob(mean.detach().unsqueeze(0).expand(3, -1, -1, -1), mean, std=std)
    assert (lp_at_mean >= lp - 1e-6).all()

    # Finite gradients flow to mean
    lp.sum().backward()
    assert mean.grad is not None
    assert torch.isfinite(mean.grad).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"noise_std": 0.0},
        {"noise_std": -0.05},
    ],
)
def test_invalid_init_raises_value_error(kwargs: dict[str, object]) -> None:
    """Invalid group_size < 2 or noise_std <= 0 raises ValueError."""
    with pytest.raises(ValueError):
        LatentNoiseExplorer(**kwargs)  # type: ignore[arg-type]
