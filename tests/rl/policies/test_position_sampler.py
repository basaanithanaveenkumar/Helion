"""Unit tests for PositionSampler (uniform and entropy_top_k modes)."""

import math

import pytest
import torch

from helion.rl.policies.position_sampler import PositionSampler


def test_position_sampler_shapes_dtypes_and_bounds() -> None:
    """Sampler returns long positions in [1, T - lookahead_k] and finite FP32 entropies."""
    torch.manual_seed(0)
    logits = torch.randn(3, 12, 16)
    sampler = PositionSampler(mode="uniform", seed=42)

    result = sampler.sample(logits, num_positions=4, lookahead_k=2)
    positions = result["positions"]
    entropies = result["entropies"]

    assert positions.shape == (3, 4)
    assert positions.dtype == torch.long
    assert (positions >= 1).all()
    assert (positions <= 12 - 2).all()

    assert entropies.shape == (3, 4)
    assert entropies.dtype == torch.float32
    assert torch.isfinite(entropies).all()
    assert (entropies >= 0.0).all()


def test_entropy_top_k_selects_from_high_entropy_pool() -> None:
    """entropy_top_k selects positions from the top ceil(N_valid * frac) entropy pool."""
    B, T, V = 2, 11, 8
    # Valid target positions for lookahead_k=1 are 1..10 (N_valid=10), predicted by logits at 0..9.
    # Make logits at indices 2 and 7 uniform (high entropy = log(8)), others peaked (~0).
    logits = torch.full((B, T, V), -20.0)
    logits[:, :, 0] = 20.0
    # High-entropy predicting positions 2 and 7 correspond to target positions 3 and 8.
    logits[:, 2, :] = 0.0
    logits[:, 7, :] = 0.0

    # ceil(10 * 0.2) == 2 -> top pool is strictly {3, 8}.
    sampler = PositionSampler(mode="entropy_top_k", entropy_top_frac=0.2, seed=7)
    result = sampler.sample(logits, num_positions=2, lookahead_k=1)
    positions = result["positions"]
    entropies = result["entropies"]

    for b in range(B):
        chosen = set(positions[b].tolist())
        assert chosen == {3, 8}
        torch.testing.assert_close(
            entropies[b],
            torch.full((2,), math.log(V), dtype=torch.float32),
            atol=1e-4,
            rtol=1e-4,
        )


def test_position_sampler_deterministic_and_numerically_stable() -> None:
    """Same seed reproduces identical positions; extreme logits produce no NaN/Inf."""
    logits = torch.tensor(
        [[[1e4, -1e4, 0.0, 0.0]] * 8],
        dtype=torch.float32,
    )
    sampler_a = PositionSampler(mode="entropy_top_k", entropy_top_frac=0.5, seed=123)
    sampler_b = PositionSampler(mode="entropy_top_k", entropy_top_frac=0.5, seed=123)

    res_a = sampler_a.sample(logits, num_positions=3, lookahead_k=1)
    res_b = sampler_b.sample(logits, num_positions=3, lookahead_k=1)

    torch.testing.assert_close(res_a["positions"], res_b["positions"])
    assert torch.isfinite(res_a["entropies"]).all()
    assert (res_a["entropies"] >= 0.0).all()


def test_position_sampler_rejects_num_positions_exceeding_valid_count() -> None:
    """Requesting more positions than valid positions in sequence raises ValueError."""
    logits = torch.randn(1, 4, 8)  # lookahead_k=2 -> valid positions are 1, 2 (count=2)
    sampler = PositionSampler(mode="uniform", seed=0)
    with pytest.raises(ValueError):
        sampler.sample(logits, num_positions=3, lookahead_k=2)
