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
    """Requirement: M4 Validator — emits val/loss, perplexity, bpb, domain_loss."""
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
    assert "val/next_token_error_rate" not in metrics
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


def test_validator_bf16_mtp_hidden_states_against_fp32_lm_head_with_loss_mask() -> None:
    """Spec 2.11: Validator(precision='bf16') handles bf16 mtp_hidden_states vs fp32 lm_head."""

    class _TinyBf16MtpModel(nn.Module):
        def __init__(self, vocab_size: int = 32, hidden_dim: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_dim)
            self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

        def forward(self, input_ids: torch.Tensor) -> dict[str, Any]:
            hidden = self.embed(input_ids).to(torch.bfloat16)
            logits = self.lm_head(hidden)
            return {
                "logits": logits,
                "mtp_hidden_states": {2: hidden, 3: hidden * 0.5},
            }

    torch.manual_seed(19)
    model = _TinyBf16MtpModel(vocab_size=32, hidden_dim=16)
    assert model.lm_head.weight.dtype == torch.float32
    batches = _make_validation_batches()
    assert all(batch["loss_mask"] is not None for batch in batches)

    metrics = Validator(max_batches=2).evaluate(
        model=model,
        loader=batches,
        device="cpu",
        precision="bf16",
    )
    assert "val/loss" in metrics and math.isfinite(metrics["val/loss"])
    assert "val/mtp/loss_ce" in metrics and math.isfinite(metrics["val/mtp/loss_ce"])
    assert "val/mtp/offset_loss/2" in metrics and math.isfinite(metrics["val/mtp/offset_loss/2"])
    assert "val/mtp/offset_loss/3" in metrics and math.isfinite(metrics["val/mtp/offset_loss/3"])


def test_validator_evaluate_all_loops_emits_loop_gain_metrics() -> None:
    """Round-3: evaluate_all_loops emits val/loop_gain/k1_minus_kmax_loss & kmax_over_k1_ppl."""

    class _LoopedGainStub(_TinyCausalModel):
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

    torch.manual_seed(23)
    model = _LoopedGainStub(vocab_size=32, hidden_dim=16)
    batches = _make_validation_batches()

    metrics = Validator().evaluate_all_loops(
        model=model,
        loader=batches,
        max_loops=4,
        device="cpu",
        precision="fp32",
    )
    assert metrics["val/loop_gain/k1_minus_kmax_loss"] == pytest.approx(
        metrics["val/k1/loss"] - metrics["val/k4/loss"]
    )
    assert metrics["val/loop_gain/kmax_over_k1_ppl"] == pytest.approx(
        metrics["val/k4/perplexity"] / metrics["val/k1/perplexity"]
    )

    single = Validator().evaluate_all_loops(
        model=model,
        loader=batches,
        max_loops=1,
        device="cpu",
        precision="fp32",
    )
    assert "val/loop_gain/k1_minus_kmax_loss" not in single
    assert "val/loop_gain/kmax_over_k1_ppl" not in single
