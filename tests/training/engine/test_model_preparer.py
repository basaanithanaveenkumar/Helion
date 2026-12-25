"""Unit tests for ModelPreparer runtime precision and checkpointing setup."""

import pytest
import torch
import torch.nn as nn

from helion.training.engine.model_preparer import ModelPreparer
from helion.training.engine.train_config import TrainConfig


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
