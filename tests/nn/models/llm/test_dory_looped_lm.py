"""Unit tests for DoryLoopedLM."""

import pytest
import torch

from helion.core.registry import MODELS
from helion.nn.models.llm.dory_looped_lm import DoryLoopedLM


def _make_tiny_dory(**overrides: object) -> DoryLoopedLM:
    """Construct a tiny CPU-friendly DoryLoopedLM for fast unit tests."""
    kwargs: dict[str, object] = {
        "vocab_size": 32,
        "model_dim": 16,
        "num_heads": 2,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 32,
        "num_prelude_layers": 1,
        "num_core_layers": 1,
        "num_coda_layers": 1,
        "num_loops": 2,
        "max_loops": 4,
        "d_cond": 8,
        "low_rank": 4,
        "prelude_use_moe": False,
        "core_use_moe": False,
        "coda_use_moe": False,
        "max_seq_len": 16,
    }
    kwargs.update(overrides)
    return DoryLoopedLM(**kwargs)  # type: ignore[arg-type]


def test_dory_looped_lm_registered() -> None:
    """DoryLoopedLM is registered in MODELS under 'dory_looped_lm'."""
    assert "dory_looped_lm" in MODELS
    assert MODELS.get("dory_looped_lm") is DoryLoopedLM


def test_dory_looped_lm_forward_variable_loops() -> None:
    """Forward supports num_loops=1 and num_loops=3 and returns expected shapes."""
    torch.manual_seed(0)
    model = _make_tiny_dory()
    input_ids = torch.randint(0, 32, (2, 6))

    out1 = model(input_ids, num_loops=1)
    out3 = model(input_ids, num_loops=3)

    assert out1["logits"].shape == (2, 6, 32)
    assert out3["logits"].shape == (2, 6, 32)
    assert float(out1["diagnostics"]["expected_loop_depth"].item()) == 1.0
    assert float(out3["diagnostics"]["expected_loop_depth"].item()) == 3.0


def test_dory_looped_lm_invalid_num_loops_raises() -> None:
    """Passing num_loops > max_loops raises ValueError."""
    model = _make_tiny_dory(max_loops=3)
    input_ids = torch.randint(0, 32, (1, 4))
    with pytest.raises(ValueError, match="num_loops"):
        model(input_ids, num_loops=4)


def test_dory_looped_lm_truncated_bptt_and_gradient_checkpointing() -> None:
    """Both truncated_bptt_steps and use_gradient_checkpointing=True support backward."""
    torch.manual_seed(0)
    input_ids = torch.randint(0, 32, (2, 5))

    model_tbptt = _make_tiny_dory(num_loops=3, truncated_bptt_steps=1)
    model_tbptt.train()
    out_tbptt = model_tbptt(input_ids)
    out_tbptt["logits"].sum().backward()
    assert model_tbptt.embedding.weight.grad is not None

    model_ckpt = _make_tiny_dory(num_loops=2, use_gradient_checkpointing=True)
    model_ckpt.train()
    out_ckpt = model_ckpt(input_ids)
    out_ckpt["logits"].sum().backward()
    assert model_ckpt.embedding.weight.grad is not None
    assert model_ckpt.adaptive_delta.gamma.grad is not None
