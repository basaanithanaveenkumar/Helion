"""Unit tests for ModelSummaryLogger parameter grouping and startup YAML logging."""

import torch.nn as nn
from loguru import logger

from helion.logging_utils.model_summary_logger import ModelSummaryLogger
from helion.training.engine.train_config import TrainConfig


def test_model_summary_logger_groups_trainable_and_frozen_and_logs_yaml() -> None:
    """Groups top-level module params accurately and emits YAML hyperparameters."""

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.head = nn.Linear(4, 2, bias=False)
            self.head.weight.requires_grad = False

    summary = ModelSummaryLogger.summarize_parameters(_Stub())
    assert summary["embed"] == (40, 0)
    assert summary["head"] == (0, 8)

    messages: list[str] = []
    hid = logger.add(messages.append, format="{message}")
    try:
        ModelSummaryLogger.log_startup(_Stub(), TrainConfig(max_steps=123, pure_bf16=True))
    finally:
        logger.remove(hid)
    joined = "\n".join(messages)
    assert "max_steps: 123" in joined
    assert "pure_bf16: true" in joined
    assert "embed: trainable=40 | non_trainable=0" in joined
    assert "head: trainable=0 | non_trainable=8" in joined
    assert "TOTAL: trainable=40 | non_trainable=8 | all=48" in joined
