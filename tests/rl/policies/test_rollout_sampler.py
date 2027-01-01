"""Unit tests for ``RolloutSampler`` causal log-probs and autoregressive sampling."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.rl.policies.rollout_sampler import RolloutSampler


class _TinyCausalLm(nn.Module):
    """Minimal deterministic causal LM mapping token IDs to vocabulary logits."""

    def __init__(self, vocab_size: int = 16, model_dim: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.head = nn.Linear(model_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        hidden = self.embed(input_ids)
        return {"logits": self.head(hidden)}


class _FixedStopLm(nn.Module):
    """Deterministic LM that emits ``stop_token_id`` on the second generated step."""

    def __init__(self, vocab_size: int, prompt_len: int, stop_token_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.prompt_len = prompt_len
        self.stop_token_id = stop_token_id

    def forward(self, input_ids: Tensor) -> Tensor:
        batch_size, seq_len = input_ids.shape
        logits = torch.full((batch_size, seq_len, self.vocab_size), -10.0)
        target = self.stop_token_id if seq_len > self.prompt_len else 3
        logits[:, -1, target] = 10.0
        return logits


def test_sequence_log_probs_exact_causal_shift_and_mask() -> None:
    """Verify ``logits[:, :-1, :]`` predicts ``sequences[:, 1:]`` and applies ``response_mask``."""
    torch.manual_seed(11)
    logits = torch.randn(2, 4, 7)
    sequences = torch.tensor([[1, 2, 3, 4], [5, 0, 6, 1]], dtype=torch.long)
    mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)

    got = RolloutSampler.sequence_log_probs(logits, sequences, response_mask=mask)

    expected_all = F.log_softmax(logits[:, :-1, :], dim=-1)
    expected = expected_all.gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1) * mask
    assert got.shape == (2, 3)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)
    assert got[0, 0].item() == 0.0
    assert got[1, 2].item() == 0.0


def test_extract_logits_supports_tensor_and_dict_rejects_invalid() -> None:
    """Verify ``extract_logits`` handles raw ``Tensor`` and ``dict['logits']``."""
    raw = torch.randn(1, 3, 5)
    assert RolloutSampler.extract_logits(raw) is raw
    assert RolloutSampler.extract_logits({"logits": raw}) is raw
    with pytest.raises(TypeError, match="Expected Tensor or dict"):
        RolloutSampler.extract_logits({"other": raw})
    with pytest.raises(TypeError, match="Expected Tensor or dict"):
        RolloutSampler.extract_logits([raw])


def test_sample_greedy_and_stochastic_group_match_full_forward_logps() -> None:
    """Verify greedy/stochastic sampling shapes, prompt mask zeros, and ``old_log_probs``."""
    torch.manual_seed(42)
    model = _TinyCausalLm(vocab_size=16, model_dim=12)
    prompt_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    greedy = RolloutSampler(max_new_tokens=4, temperature=0.0, pad_token_id=0)
    g_out = greedy.sample(model, prompt_ids, num_samples=1)
    assert g_out["sequences"].shape == (1, 7)
    assert g_out["response_mask"].shape == (1, 6)
    assert g_out["old_log_probs"].shape == (1, 6)
    assert int(g_out["prompt_len"].item()) == 3
    assert int(g_out["generated_len"].item()) == 4
    assert torch.all(g_out["response_mask"][:, :2] == 0.0)
    assert torch.all(g_out["response_mask"][:, 2:] == 1.0)

    with torch.no_grad():
        full_logits = model(g_out["sequences"])["logits"]
        recomputed = RolloutSampler.sequence_log_probs(
            full_logits, g_out["sequences"], g_out["response_mask"]
        )
    torch.testing.assert_close(g_out["old_log_probs"], recomputed, atol=1e-5, rtol=1e-5)

    torch.manual_seed(99)
    stochastic = RolloutSampler(max_new_tokens=3, temperature=0.8, top_p=0.9, pad_token_id=0)
    s_out = stochastic.sample(model, prompt_ids, num_samples=3)
    assert s_out["sequences"].shape == (3, 6)
    assert s_out["response_mask"].shape == (3, 5)
    assert s_out["old_log_probs"].shape == (3, 5)
    assert torch.all(s_out["response_mask"][:, :2] == 0.0)


def test_sample_stop_token_ids_stops_early() -> None:
    """Verify generation halts early once all sequences emit a stop token."""
    model = _FixedStopLm(vocab_size=10, prompt_len=2, stop_token_id=9)
    prompt_ids = torch.tensor([[1, 2], [4, 5]], dtype=torch.long)
    sampler = RolloutSampler(max_new_tokens=6, temperature=0.0, stop_token_ids=(9,), pad_token_id=0)

    out = sampler.sample(model, prompt_ids, num_samples=1)

    assert int(out["generated_len"].item()) == 2
    assert out["sequences"].shape == (2, 4)
    assert torch.all(out["sequences"][:, -1] == 9)
    assert torch.all(out["response_mask"][:, :1] == 0.0)
    assert torch.all(out["response_mask"][:, 1:] == 1.0)


def test_rollout_sampler_invalid_args_raise() -> None:
    """Verify invalid constructor and ``sample`` arguments raise ``ValueError``."""
    with pytest.raises(ValueError, match="max_new_tokens"):
        RolloutSampler(max_new_tokens=0)
    with pytest.raises(ValueError, match="temperature"):
        RolloutSampler(temperature=-0.5)
    with pytest.raises(ValueError, match="top_p"):
        RolloutSampler(top_p=0.0)

    sampler = RolloutSampler(max_new_tokens=2)
    model = _TinyCausalLm()
    with pytest.raises(ValueError, match="prompt_ids"):
        sampler.sample(model, torch.tensor([1, 2]), num_samples=1)
    with pytest.raises(ValueError, match="num_samples"):
        sampler.sample(model, torch.tensor([[1, 2]]), num_samples=0)
