"""Unit tests for ModelPreparer runtime precision and checkpointing setup."""

import copy

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.training.engine.model_preparer import ModelPreparer
from helion.training.engine.train_config import TrainConfig


class _TinyCoreBlock(nn.Module):
    """Minimal residual-compatible block for testing nested ElrLoopRunner."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"tokens": torch.tanh(self.proj(tokens))}


class _NestedElrModel(nn.Module):
    """Wrapper holding an ElrLoopRunner as a nested submodule."""

    def __init__(self, truncated_bptt_steps: int | None = None) -> None:
        super().__init__()
        self.core = ElrLoopRunner(
            block=_TinyCoreBlock(dim=8),
            model_dim=8,
            num_loops=3,
            d_cond=4,
            low_rank=2,
            truncated_bptt_steps=truncated_bptt_steps,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.core(tokens=tokens)["tokens"]


def test_model_preparer_handles_pure_bf16_and_validation() -> None:
    """pure_bf16 casts weights to bf16 and rejects non-bf16 precision."""
    bad = TrainConfig(precision="fp32", pure_bf16=True)
    with pytest.raises(ValueError, match="pure_bf16=True requires precision='bf16'"):
        ModelPreparer.prepare(nn.Linear(4, 4), bad, torch.device("cpu"))

    ok = TrainConfig(precision="bf16", pure_bf16=True)
    moved = ModelPreparer.prepare(nn.Linear(4, 4), ok, torch.device("cpu"))
    assert all(p.dtype == torch.bfloat16 for p in moved.parameters())


def test_model_preparer_calls_set_gradient_checkpointing() -> None:
    """Calls recursive set_gradient_checkpointing when available on model."""
    calls: list[tuple[bool, int]] = []

    class _CkptStub(nn.Module):
        def set_gradient_checkpointing(self, enabled: bool, every_n_layers: int = 1) -> None:
            calls.append((enabled, every_n_layers))

    cfg = TrainConfig(use_gradient_checkpointing=True, checkpoint_every_n_layers=2)
    ModelPreparer.prepare(_CkptStub(), cfg, torch.device("cpu"))
    assert calls == [(True, 2)]


def test_model_preparer_propagates_default_none_tbptt() -> None:
    """Default TrainConfig() propagates truncated_bptt_steps=None onto nested ElrLoopRunner."""
    model = _NestedElrModel(truncated_bptt_steps=2)
    assert model.core.truncated_bptt_steps == 2

    ModelPreparer.prepare(model, TrainConfig(), torch.device("cpu"))
    assert model.core.truncated_bptt_steps is None


def test_model_preparer_propagates_tbptt_and_changes_gradients() -> None:
    """Explicit truncated_bptt_steps=1 propagates to ElrLoopRunner and alters 3-loop gradients."""
    torch.manual_seed(0)
    full_model = _NestedElrModel(truncated_bptt_steps=None)
    # Give adaptive_delta non-zero weights so loop outputs contribute across all 3 loops.
    with torch.no_grad():
        for p in full_model.core.adaptive_delta.parameters():
            p.fill_(0.25)
    trunc_model = copy.deepcopy(full_model)

    ModelPreparer.prepare(full_model, TrainConfig(truncated_bptt_steps=None), torch.device("cpu"))
    ModelPreparer.prepare(trunc_model, TrainConfig(truncated_bptt_steps=1), torch.device("cpu"))
    assert full_model.core.truncated_bptt_steps is None
    assert trunc_model.core.truncated_bptt_steps == 1

    x = torch.randn(2, 4, 8)
    full_model(x).pow(2).mean().backward()
    trunc_model(x).pow(2).mean().backward()

    full_grad = full_model.core.block.proj.weight.grad
    trunc_grad = trunc_model.core.block.proj.weight.grad
    assert full_grad is not None and trunc_grad is not None
    assert not torch.allclose(full_grad, trunc_grad)


def test_train_config_rejects_bool_truncated_bptt_steps() -> None:
    """TrainConfig rejects boolean values for truncated_bptt_steps."""
    with pytest.raises(ValidationError):
        TrainConfig(truncated_bptt_steps=True)  # type: ignore[arg-type]
