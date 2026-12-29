"""Tests for LoopSplitSampler Dory2.0 4:1:1:1 proportions and validation."""

from collections import Counter

import pytest

from helion.rl.policies.loop_split_sampler import LoopSplitSampler


def test_default_loop_split_matches_4_1_1_1() -> None:
    sampler = LoopSplitSampler(seed=0)
    counts = Counter(sampler.allocate_batch(700))
    assert counts == {4: 400, 3: 100, 2: 100, 1: 100}


def test_loop_split_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        LoopSplitSampler(weights={})
    with pytest.raises(ValueError, match="positive"):
        LoopSplitSampler(weights={4: 0})
    with pytest.raises(ValueError, match="batch_size"):
        LoopSplitSampler().allocate_batch(0)
