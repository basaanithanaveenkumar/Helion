"""Unit tests for ThoughtRolloutEngine."""

import pytest
import torch
import torch.nn as nn

from helion.rl.policies.thought_rollout_engine import ThoughtRolloutEngine


class _BiasedLm(nn.Module):
    """Tiny LM whose output logits are dominated by a configurable preferred token."""

    def __init__(self, vocab_size: int = 16, preferred_token: int = 1) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.preferred_token = preferred_token
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        B, T = input_ids.shape
        logits = torch.full((B, T, self.vocab_size), -20.0, device=input_ids.device)
        logits[:, :, self.preferred_token] = 20.0
        return {"logits": logits + self.bias}


def test_thought_rollout_respects_min_thought_tokens_and_closes_on_think_end() -> None:
    """min_thought_tokens blocks </think> early; sampling </think> later closes & masks tail."""
    think_start_id = 14
    think_end_id = 15
    model = _BiasedLm(vocab_size=16, preferred_token=think_end_id)
    engine = ThoughtRolloutEngine(
        think_start_id=think_start_id,
        think_end_id=think_end_id,
        max_thought_tokens=8,
        min_thought_tokens=3,
        temperature=0.8,
        dynamic_budget=False,
        min_budget_tokens=3,
        use_kv_cache=False,
        seed=42,
    )
    prefix_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = engine.rollout(model=model, prefix_ids=prefix_ids, group_size=4)

    expected_keys = {
        "thought_ids",
        "old_log_probs",
        "thought_mask",
        "truncated",
        "closed",
        "thought_lengths",
        "thought_entropy",
    }
    assert expected_keys.issubset(out.keys())

    G, L = out["thought_ids"].shape
    assert G == 4
    assert 3 < L <= 8

    # Steps before min_thought_tokens must NOT be think_end_id.
    assert (out["thought_ids"][:, :3] != think_end_id).all()
    # All rollouts should close once think_end_id is allowed.
    assert out["closed"].all()
    assert not out["truncated"].any()
    assert (out["thought_lengths"] >= 4).all()

    # Tokens strictly after thought_lengths must be masked out (thought_mask == 0).
    for g in range(G):
        length = int(out["thought_lengths"][g].item())
        assert out["thought_mask"][g, :length].all()
        if length < L:
            assert (out["thought_mask"][g, length:] == 0).all()


def test_thought_rollout_truncates_when_budget_exhausted_without_think_end() -> None:
    """When </think> is never sampled before max_thought_tokens, truncated=True and closed=False."""
    think_start_id = 14
    think_end_id = 15
    model = _BiasedLm(vocab_size=16, preferred_token=2)
    engine = ThoughtRolloutEngine(
        think_start_id=think_start_id,
        think_end_id=think_end_id,
        max_thought_tokens=5,
        min_thought_tokens=1,
        temperature=0.8,
        dynamic_budget=False,
        min_budget_tokens=2,
        use_kv_cache=False,
        seed=7,
    )
    prefix_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = engine.rollout(model=model, prefix_ids=prefix_ids, group_size=3)

    assert out["thought_ids"].shape == (3, 5)
    assert out["truncated"].all()
    assert not out["closed"].any()
    assert (out["thought_lengths"] == 5).all()
    assert torch.isfinite(out["old_log_probs"]).all()
    assert torch.isfinite(out["thought_entropy"]).all()


@pytest.mark.parametrize("use_kv_cache", [False, True])
def test_thought_rollout_dynamic_budget_respects_bounds(use_kv_cache: bool) -> None:
    """dynamic_budget=True samples a budget within [min_budget_tokens, max_thought_tokens]."""
    model = _BiasedLm(vocab_size=16, preferred_token=3)
    engine = ThoughtRolloutEngine(
        think_start_id=14,
        think_end_id=15,
        max_thought_tokens=10,
        min_thought_tokens=1,
        temperature=1.0,
        dynamic_budget=True,
        min_budget_tokens=4,
        use_kv_cache=use_kv_cache,
        seed=99,
    )
    prefix_ids = torch.tensor([[1, 2]], dtype=torch.long)
    out = engine.rollout(model=model, prefix_ids=prefix_ids, group_size=2)

    L = out["thought_ids"].shape[1]
    assert 4 <= L <= 10
    assert out["old_log_probs"].shape == (2, L)
    assert out["thought_mask"].shape == (2, L)
