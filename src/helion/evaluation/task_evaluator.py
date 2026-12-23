"""Checkpoint-only periodic task evaluation wrapper around optional ``lm-eval``."""

import importlib.util
from pathlib import Path
from typing import Any


class TaskEvaluator:
    """Runs periodic benchmark tasks (HellaSwag, ARC, MMLU, HumanEval, MBPP, GSM8K)
    against saved checkpoints via optional ``lm_eval``.
    """

    def __init__(self, default_tasks: list[str] | None = None) -> None:
        """Configure optional default benchmark task list."""
        self.default_tasks = list(default_tasks) if default_tasks else []

    def is_available(self) -> bool:
        """Return whether ``lm_eval`` is importable in the current environment."""
        return importlib.util.find_spec("lm_eval") is not None

    def evaluate(
        self,
        checkpoint_path: str | Path,
        tasks: list[str] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Run ``tasks`` on ``checkpoint_path``; returns ``{}`` if ``tasks`` is empty,
        or raises ``ImportError`` with install instructions if ``lm_eval`` is missing.
        """
        selected = self.default_tasks if tasks is None else list(tasks)
        if not selected:
            return {}
        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found for task evaluation: {ckpt}")
        if not self.is_available():
            raise ImportError(
                "Optional dependency 'lm-eval' is not installed. "
                "Install with: pip install 'helion[eval]'"
            )
        import lm_eval

        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={ckpt}",
            tasks=selected,
            limit=limit,
        )
        return dict(results.get("results", {}))
