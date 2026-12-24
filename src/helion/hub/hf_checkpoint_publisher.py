"""Publishes the best validation checkpoint and training summary to Hugging Face Hub."""

import json
from pathlib import Path
from typing import Any

from loguru import logger


class HfCheckpointPublisher:
    """Uploads best validation checkpoint plus dataset/batch/mixture metadata to HF Hub."""

    def __init__(self, repo_id: str, private: bool = True) -> None:
        """Store target Hugging Face repository ID and visibility flag."""
        if not repo_id or "/" not in repo_id:
            raise ValueError(f"Expected HF repo_id like 'org/name', got {repo_id!r}.")
        self.repo_id = repo_id
        self.private = private

    @staticmethod
    def build_training_summary(
        *,
        num_samples: int,
        num_batches: int,
        batch_size: int,
        grad_accum_steps: int,
        datasets: list[str],
        mixture_weights: dict[str, float],
        best_val_metrics: dict[str, float],
        data_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build JSON-serializable training summary metadata saved next to the checkpoint."""
        effective_batch = batch_size * grad_accum_steps
        return {
            "num_samples": num_samples,
            "num_batches": num_batches,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch_size": effective_batch,
            "effective_total_samples": num_batches * effective_batch,
            "datasets": list(datasets),
            "training_mixture": dict(mixture_weights),
            "best_val_metrics": dict(best_val_metrics),
            "data_info": dict(data_info or {}),
        }

    def publish_best(
        self,
        checkpoint_path: str | Path,
        summary: dict[str, Any],
        path_in_repo: str = "best",
        api: Any | None = None,
    ) -> str:
        """Upload ``checkpoint_path`` and ``training_summary.json`` to Hugging Face Hub."""
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Best checkpoint not found: {ckpt}")
        summary_path = ckpt.parent / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        api.create_repo(
            repo_id=self.repo_id, repo_type="model", private=self.private, exist_ok=True
        )
        api.upload_file(
            path_or_fileobj=str(ckpt),
            path_in_repo=f"{path_in_repo}/{ckpt.name}",
            repo_id=self.repo_id,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo=f"{path_in_repo}/training_summary.json",
            repo_id=self.repo_id,
            repo_type="model",
        )
        url = f"https://huggingface.co/{self.repo_id}/tree/main/{path_in_repo}"
        logger.info(f"Published best checkpoint + training_summary.json to {url}")
        return url
