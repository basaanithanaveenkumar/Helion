"""Unit tests for held-out Validator (docs/specs/llm_pretrain.md §5 M4)."""

import inspect
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from helion.evaluation.validator import Validator


class _TinyCausalModel(nn.Module):
    """Deterministic tiny causal LM returning HelionLM-compatible logits dict."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del attention_mask
        hidden = self.embed(input_ids)
        return {
            "logits": self.head(hidden),
            "mtp_logits": None,
            "aux_losses": {},
            "diagnostics": {},
        }


def _make_validation_batches() -> list[dict[str, torch.Tensor]]:
    """Create deterministic synthetic packed batches covering two domains."""
    torch.manual_seed(42)
    batches: list[dict[str, torch.Tensor]] = []
    for batch_idx in range(3):
        input_ids = torch.randint(0, 24, (2, 8), dtype=torch.long)
        labels = torch.randint(0, 24, (2, 8), dtype=torch.long)
        loss_mask = torch.ones((2, 8), dtype=torch.float32)
        loss_mask[1, -2:] = 0.0
        batches.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "loss_mask": loss_mask,
                "domain_id": torch.tensor([0, 1], dtype=torch.long),
                "num_bytes": torch.tensor([24 + batch_idx, 18 + batch_idx], dtype=torch.long),
            }
        )
    return batches


def test_validator_computes_overall_and_per_domain_metrics() -> None:
    """Requirement: M4 Validator — emits val/loss, perplexity, error_rate, bpb, domain_loss."""
    torch.manual_seed(42)
    model = _TinyCausalModel(vocab_size=32, hidden_dim=16)
    model.train()
    batches = _make_validation_batches()

    validator = Validator(ignore_index=-100)
    metrics = validator.evaluate(
        model=model,
        loader=batches,
        device="cpu",
        precision="fp32",
        domain_names={0: "english", 1: "code"},
    )

    assert "val/loss" in metrics and math.isfinite(metrics["val/loss"])
    assert metrics["val/perplexity"] == pytest.approx(math.exp(metrics["val/loss"]), rel=1e-4)
    assert 0.0 <= metrics["val/next_token_error_rate"] <= 1.0
    assert metrics["val/bits_per_byte"] > 0.0
    assert "val/domain_loss/english" in metrics
    assert "val/domain_loss/code" in metrics
    # Validator must run under no_grad and restore model.training state.
    assert model.training is True
    assert all(param.grad is None for param in model.parameters())


def test_validator_respects_max_batches_cap() -> None:
    """Requirement: M4 Validator — max_batches caps how many batches are evaluated."""
    assert "max_batches" in inspect.signature(Validator.__init__).parameters
    torch.manual_seed(7)
    model = _TinyCausalModel(vocab_size=32, hidden_dim=16)
    batches = _make_validation_batches()

    consumed = 0

    def _counting_iter() -> Any:
        nonlocal consumed
        for item in batches:
            consumed += 1
            yield item

    validator = Validator(max_batches=1)
    metrics = validator.evaluate(
        model=model,
        loader=_counting_iter(),
        device="cpu",
        precision="fp32",
    )
    assert consumed == 1
    assert "val/loss" in metrics


def test_validator_evaluate_all_loops_emits_per_k_domain_and_pos_metrics() -> None:
    """evaluate_all_loops emits val/k{k}/... with domain_perplexity and pos_loss buckets."""

    class _LoopedStub(_TinyCausalModel):
        num_loops = 2
        max_loops = 4

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            num_loops: int | None = None,
        ) -> dict[str, Any]:
            out = super().forward(input_ids, attention_mask)
            scale = float(num_loops or 1)
            out["logits"] = out["logits"] * scale
            return out

    model = _LoopedStub(vocab_size=32, hidden_dim=16)
    batches = _make_validation_batches()
    metrics = Validator().evaluate_all_loops(
        model=model,
        loader=batches,
        max_loops=4,
        device="cpu",
        precision="fp32",
        domain_names={0: "python", 1: "math"},
    )
    for k in range(1, 5):
        assert f"val/k{k}/loss" in metrics
        assert f"val/k{k}/perplexity" in metrics
        assert f"val/k{k}/bits_per_byte" in metrics
        assert f"val/k{k}/domain_loss/python" in metrics
        assert f"val/k{k}/domain_perplexity/python" in metrics
        assert f"val/k{k}/domain_loss/math" in metrics
        assert f"val/k{k}/domain_perplexity/math" in metrics
        assert f"val/k{k}/pos_loss/0_512" in metrics
    assert metrics["val/loss"] == pytest.approx(metrics["val/k2/loss"])
    assert metrics["val/k1/loss"] != pytest.approx(metrics["val/k4/loss"])
