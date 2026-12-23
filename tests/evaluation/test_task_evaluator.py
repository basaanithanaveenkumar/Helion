"""Unit tests for TaskEvaluator optional lm-eval wrapper (docs/specs/llm_pretrain.md §5 M4)."""

import sys
from pathlib import Path

import pytest

from helion.evaluation.task_evaluator import TaskEvaluator


def test_task_evaluator_empty_tasks_returns_empty_dict(tmp_path: Path) -> None:
    """Requirement: M4 TaskEvaluator — empty task list returns {} without requiring lm_eval."""
    ckpt = tmp_path / "dummy.pt"
    ckpt.write_bytes(b"placeholder")

    evaluator = TaskEvaluator(default_tasks=[])
    assert evaluator.evaluate(ckpt, tasks=[]) == {}
    assert evaluator.evaluate(ckpt, tasks=None) == {}


def test_task_evaluator_missing_lm_eval_raises_helpful_import_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requirement: M4 TaskEvaluator — missing lm_eval gives is_available=False & ImportError."""
    monkeypatch.setitem(sys.modules, "lm_eval", None)
    ckpt = tmp_path / "step_0000100.pt"
    ckpt.write_bytes(b"placeholder")

    evaluator = TaskEvaluator(default_tasks=["hellaswag"])
    assert evaluator.is_available() is False
    with pytest.raises(ImportError, match=r"lm[-_]eval"):
        evaluator.evaluate(ckpt, tasks=["hellaswag"], limit=4)
