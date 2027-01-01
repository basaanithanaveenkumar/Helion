"""Multi-step DPO training loop with loguru persistence, TensorBoard, and checkpoints."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.optim import Optimizer

from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.metrics.quality.dpo_metrics import DpoMetrics
from helion.rl.config.dpo_config import DpoConfig
from helion.rl.pipelines.dpo_step import DpoStep


class DpoRunner:
    """Orchestrates multi-step DPO training, metric logging, and checkpoint save/resume."""

    def __init__(
        self,
        config: DpoConfig,
        model: nn.Module,
        optimizer: Optimizer,
        ref_model: nn.Module | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Initialize DPO step runner, metrics accumulator, and output directory."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.output_dir = Path(config.output_dir)
        self.step_runner = DpoStep(config, model, optimizer, ref_model=ref_model, device=device)
        self.metrics = DpoMetrics()
        self.global_step = 0

    def save_checkpoint(self, step: int) -> Path:
        """Write ``step_XXXX.pt`` and ``latest.pt`` containing model, optimizer, and step."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "step": int(step),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config.model_dump(by_alias=True),
        }
        ckpt_path = self.output_dir / f"step_{step:06d}.pt"
        latest_path = self.output_dir / "latest.pt"
        torch.save(payload, ckpt_path)
        torch.save(payload, latest_path)
        logger.info("Saved DPO checkpoint at step {} -> {}", step, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore model, optimizer, and ``global_step`` from a DPO checkpoint file."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"DPO checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.global_step = int(payload["step"])
        logger.info("Resumed DPO checkpoint from {} at step {}", ckpt_path, self.global_step)
        return self.global_step

    @staticmethod
    def _next_microbatches(
        iterator: Iterator[dict[str, Tensor]],
        source: Iterable[dict[str, Tensor]],
        count: int,
    ) -> tuple[list[dict[str, Tensor]], Iterator[dict[str, Tensor]]]:
        """Collect ``count`` microbatches, cycling the iterable cleanly on exhaustion."""
        batches: list[dict[str, Tensor]] = []
        while len(batches) < count:
            try:
                batches.append(next(iterator))
            except StopIteration:
                iterator = iter(source)
                batches.append(next(iterator))
        return batches, iterator

    def train(
        self,
        batches: Iterable[dict[str, Tensor]],
        resume_from: str | Path | None = None,
    ) -> dict[str, float]:
        """Run DPO training up to ``config.max_steps`` with ``train.log`` and TensorBoard."""
        configure_logging(self.output_dir)
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        tb = TensorBoardLogger(self.output_dir / "tb")
        batch_iter = iter(batches)
        last_metrics: dict[str, float] = {}
        try:
            for step in range(self.global_step + 1, self.config.max_steps + 1):
                microbatches, batch_iter = self._next_microbatches(
                    batch_iter, batches, self.config.grad_accum_steps
                )
                step_out = self.step_runner.run_step(microbatches)
                self.global_step = step
                self.metrics.update(step_out)
                if step == 1 or step % self.config.log_every_steps == 0 or step == self.config.max_steps:  # noqa: E501
                    last_metrics = self.metrics.compute()
                    summary = " ".join(f"{k}={v:.4f}" for k, v in sorted(last_metrics.items()))
                    logger.info("[dpo] step={} {}", step, summary)
                    tb.log_scalars(step, last_metrics)
                    self.metrics.reset()
                if step % self.config.save_every_steps == 0 or step == self.config.max_steps:
                    self.save_checkpoint(step)
        finally:
            tb.close()
        return last_metrics
