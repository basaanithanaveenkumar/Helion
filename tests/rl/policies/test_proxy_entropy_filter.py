"""Unit tests for ProxyEntropyFilter."""

from __future__ import annotations

import math

import torch

from helion.rl.policies.proxy_entropy_filter import ProxyEntropyFilter


def test_forward_output_shapes_dtypes_and_splits() -> None:
    filt = ProxyEntropyFilter(
        top_k=16,
        min_entropy_threshold=0.5,
        entropy_thresholds=(0.5, 1.0, 1.5),
    )
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32)
    out = filt(logits)

    entropies = out["entropies"]
    selected_mask = out["selected_mask"]
    splits = out["difficulty_splits"]

    assert entropies.shape == (2, 5)
    assert entropies.dtype == torch.float32
    assert selected_mask.shape == (2, 5)
    assert selected_mask.dtype == torch.bool
    assert torch.equal(selected_mask, entropies >= 0.5)

    assert set(splits.keys()) == {"easy", "medium", "hard"}
    assert torch.equal(splits["easy"], entropies >= 0.5)
    assert torch.equal(splits["medium"], entropies >= 1.0)
    assert torch.equal(splits["hard"], entropies >= 1.5)


def test_peaky_and_neg_inf_logits_have_no_nan_forward_or_backward() -> None:
    filt = ProxyEntropyFilter(top_k=4, min_entropy_threshold=0.5)
    logits = torch.tensor(
        [[[10.0, -float("inf"), -float("inf"), -float("inf"), -100.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    out = filt(logits)
    entropies = out["entropies"]

    assert torch.isfinite(entropies).all()
    torch.testing.assert_close(entropies, torch.zeros_like(entropies), atol=1e-5, rtol=1e-5)

    entropies.sum().backward()
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()


def test_uniform_logits_give_log_k_entropy() -> None:
    k = 8
    filt = ProxyEntropyFilter(top_k=k, min_entropy_threshold=0.5)
    logits = torch.zeros(1, 3, 20, dtype=torch.float32)
    out = filt(logits)

    expected = torch.full((1, 3), math.log(k), dtype=torch.float32)
    torch.testing.assert_close(out["entropies"], expected, atol=1e-5, rtol=1e-5)


def test_vocab_smaller_than_top_k() -> None:
    filt = ProxyEntropyFilter(top_k=16, min_entropy_threshold=0.5)
    logits = torch.zeros(2, 4, 5, dtype=torch.float32)
    out = filt(logits)

    expected = torch.full((2, 4), math.log(5), dtype=torch.float32)
    torch.testing.assert_close(out["entropies"], expected, atol=1e-5, rtol=1e-5)
