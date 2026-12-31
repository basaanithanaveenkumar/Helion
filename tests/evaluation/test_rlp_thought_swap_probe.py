"""Unit tests for RlpThoughtSwapProbe."""

import pytest
import torch
import torch.nn as nn

from helion.evaluation.rlp_thought_swap_probe import RlpThoughtSwapProbe


class _TinyProbeLm(nn.Module):
    """Minimal LM for counterfactual and EMA integrity probe tests."""

    def __init__(self, vocab_size: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(self.embed(input_ids))}


def test_evaluate_counterfactual_returns_expected_keys_and_types() -> None:
    """evaluate_counterfactual returns NLLs, info gains, and boolean passes_counterfactual."""
    torch.manual_seed(0)
    model = _TinyProbeLm(vocab_size=32, dim=16)
    probe = RlpThoughtSwapProbe(think_start_id=30, think_end_id=31, min_gain=0.0)

    prefix_ids = torch.randint(0, 28, (3, 4), dtype=torch.long)
    thought_ids = torch.randint(0, 28, (3, 3), dtype=torch.long)
    target_ids = torch.randint(0, 28, (3, 2), dtype=torch.long)

    result = probe.evaluate_counterfactual(
        model=model,
        prefix_ids=prefix_ids,
        thought_ids=thought_ids,
        target_ids=target_ids,
    )

    expected_keys = {
        "trained_nll",
        "no_thought_nll",
        "shuffled_nll",
        "info_gain_vs_nothink",
        "info_gain_vs_shuffled",
        "passes_counterfactual",
    }
    assert expected_keys.issubset(result.keys())
    assert isinstance(result["passes_counterfactual"], bool)
    for key in expected_keys - {"passes_counterfactual"}:
        assert torch.isfinite(torch.tensor(float(result[key])))


def test_check_ema_integrity_identical_models_ratio_is_one() -> None:
    """Identical student and teacher yield ppl_ratio == 1.0 and pass integrity check."""
    torch.manual_seed(1)
    student = _TinyProbeLm(vocab_size=32, dim=16)
    probe = RlpThoughtSwapProbe(think_start_id=30, think_end_id=31, min_gain=0.0)
    input_ids = torch.randint(0, 28, (2, 6), dtype=torch.long)

    result = probe.check_ema_integrity(
        student=student,
        teacher=student,
        input_ids=input_ids,
        max_ppl_ratio=2.0,
    )

    assert "student_nothink_ppl" in result
    assert "ema_nothink_ppl" in result
    assert "ppl_ratio" in result
    assert float(result["ppl_ratio"]) == pytest.approx(1.0, abs=1e-5)

    # Check that a boolean pass flag is present and True.
    bool_flags = [v for v in result.values() if isinstance(v, bool)]
    assert len(bool_flags) >= 1
    assert all(bool_flags)


def test_format_traces_returns_non_empty_strings() -> None:
    """format_traces returns one non-empty formatted string per item."""
    probe = RlpThoughtSwapProbe(think_start_id=30, think_end_id=31)
    prefix_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    thought_ids = torch.tensor([[5, 6, 31], [7, 8, 31]], dtype=torch.long)
    target_ids = torch.tensor([[9], [10]], dtype=torch.long)
    rewards = torch.tensor([0.42, -0.15], dtype=torch.float32)

    traces = probe.format_traces(
        prefix_ids=prefix_ids,
        thought_ids=thought_ids,
        target_ids=target_ids,
        rewards=rewards,
        decode_fn=None,
    )

    assert isinstance(traces, list)
    assert len(traces) == 2
    assert all(isinstance(t, str) and len(t.strip()) > 0 for t in traces)
