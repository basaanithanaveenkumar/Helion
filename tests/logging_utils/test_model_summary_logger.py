"""Unit tests for ModelSummaryLogger parameter grouping, tied detection, and YAML logging."""

import torch.nn as nn
from loguru import logger

from helion.logging_utils.model_summary_logger import ModelSummaryLogger
from helion.training.engine.train_config import TrainConfig


def test_model_summary_logger_formats_table_and_tied_weights() -> None:
    """Groups params, detects tied storage, formats box table, and emits YAML hyperparameters."""

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.head = nn.Linear(4, 2, bias=False)
            self.head.weight.requires_grad = False
            self.tied = nn.Linear(4, 10, bias=False)
            self.tied.weight = self.embed.weight

    stub = _Stub()
    summary = ModelSummaryLogger.summarize_parameters(stub)
    assert summary["embed"] == (40, 0)
    assert summary["head"] == (0, 8)
    assert summary["tied"] == (40, 0)

    messages: list[str] = []
    hid = logger.add(messages.append, format="{message}")
    try:
        ModelSummaryLogger.log_startup(stub, TrainConfig(max_steps=123, pure_bf16=True))
    finally:
        logger.remove(hid)
    joined = "\n".join(messages)
    assert "max_steps: 123" in joined
    assert "pure_bf16: true" in joined
    assert "Model Parameter Summary" in joined
    assert "embed" in joined and "40" in joined
    assert "tied -> embed" in joined
    assert "TOTAL (uniq)" in joined and "│           40 │             8 │ 100.0% │" in joined
