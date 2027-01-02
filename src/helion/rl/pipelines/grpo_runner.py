"""End-to-end online GRPO/RLVR training loop extending ``RlvrStep`` with rollouts and logging."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.optim import Optimizer

from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.metrics.quality.grpo_metrics import GrpoMetrics
from helion.rl.config.grpo_config import GrpoConfig
from helion.rl.pipelines.rlvr_step import RlvrStep
from helion.rl.policies.rollout_sampler import RolloutSampler

GroupRewardFn = Callable[[Tensor, int, str], Tensor]


class GrpoRunner:
    """Orchestrates group rollout sampling, verifiable rewards, ``RlvrStep``, and checkpoints."""

    def __init__(
        self,
        config: GrpoConfig,
        model: nn.Module,
        optimizer: Optimizer,
        reward_fn: GroupRewardFn,
        sampler: RolloutSampler | None = None,
        ref_model: nn.Module | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Bind GRPO config, policy model, optimizer, verifier reward function, and sampler."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.reward_fn = reward_fn
        self.ref_model = ref_model
        self.device = device
        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)
        self.output_dir = Path(config.output_dir)
        self.sampler = sampler or RolloutSampler(
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        self.step_runner = RlvrStep(config=config, model=model, optimizer=optimizer)
        self.metrics = GrpoMetrics()
        self.global_step = 0

    def save_checkpoint(self, step: int) -> Path:
        """Save policy model, optimizer, step, and config to ``step_XXXXXX.pt`` and ``latest.pt``."""  # noqa: E501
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
        logger.info("Saved GRPO checkpoint at step {} -> {}", step, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore policy model, optimizer, and ``global_step`` from a GRPO checkpoint."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"GRPO checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.global_step = int(payload["step"])
        logger.info("Resumed GRPO checkpoint from {} at step {}", ckpt_path, self.global_step)
        return self.global_step

    def _autocast(self) -> Any:
        """Return CUDA BF16 autocast context when enabled, else a no-op context."""
        if (
            self.config.precision == "bf16"
            and self.device is not None
            and self.device.type == "cuda"
        ):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _compute_ref_logps(self, sequences: Tensor, response_mask: Tensor) -> Tensor | None:
        """Compute frozen reference log-probs ``(G, T-1)`` when KL regularization is active."""
        if self.ref_model is None or self.config.kl_coeff <= 0.0:
            return None
        with torch.no_grad(), self._autocast():
            ref_out = self.ref_model(sequences)
            ref_logits = RolloutSampler.extract_logits(ref_out)  # (G, T, V)
            ref_logps = RolloutSampler.sequence_log_probs(ref_logits, sequences, response_mask)  # (G, T-1)  # noqa: E501
        return ref_logps.float()

    def _run_single_step(self, step: int, item: dict[str, Any]) -> dict[str, float]:
        """Sample rollouts, score rewards, and execute one GRPO update step."""
        prompt_ids: Tensor = item["prompt_ids"]
        if self.device is not None:
            prompt_ids = prompt_ids.to(self.device)
        prompt_id = str(item.get("prompt_id", f"prompt_{step}"))
        target = str(item.get("target", ""))
        with self._autocast():
            rollout = self.sampler.sample(
                self.model, prompt_ids, num_samples=self.config.group_size
            )
        sequences = rollout["sequences"]  # (G, T)
        response_mask = rollout["response_mask"]  # (G, T-1)
        old_log_probs = rollout["old_log_probs"]  # (G, T-1)
        prompt_len = int(rollout["prompt_len"].item())
        rewards = self.reward_fn(sequences, prompt_len, target).to(sequences.device)  # (G,)
        self.model.train()
        with self._autocast():
            logits = RolloutSampler.extract_logits(self.model(sequences))  # (G, T, V)
            log_probs = RolloutSampler.sequence_log_probs(logits, sequences, response_mask)  # (G, T-1)  # noqa: E501
        ref_log_probs = self._compute_ref_logps(sequences, response_mask)
        return self.step_runner.run_step(
            prompt_id=prompt_id,
            log_probs=log_probs.float(),
            old_log_probs=old_log_probs.detach().float(),
            rewards=rewards.float(),
            ref_log_probs=ref_log_probs,
            token_mask=response_mask,
        )

    @staticmethod
    def _next_item(
        iterator: Iterator[dict[str, Any]], source: Iterable[dict[str, Any]]
    ) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
        """Yield next prompt item, cycling finite iterables cleanly."""
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(source)
            return next(iterator), iterator

    def train(
        self,
        prompt_items: Iterable[dict[str, Any]],
        resume_from: str | Path | None = None,
    ) -> dict[str, float]:
        """Run online GRPO up to ``config.max_steps`` with ``train.log`` and TensorBoard."""
        configure_logging(self.output_dir)
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        tb = TensorBoardLogger(self.output_dir / "tb")
        item_iter = iter(prompt_items)
        last_metrics: dict[str, float] = {}
        try:
            for step in range(self.global_step + 1, self.config.max_steps + 1):
                item, item_iter = self._next_item(item_iter, prompt_items)
                step_out = self._run_single_step(step, item)
                self.global_step = step
                self.metrics.update(step_out)
                if step == 1 or step % self.config.log_every_steps == 0 or step == self.config.max_steps:  # noqa: E501
                    last_metrics = self.metrics.compute()
                    summary = " ".join(f"{k}={v:.4f}" for k, v in sorted(last_metrics.items()))
                    logger.info("[grpo] step={} {}", step, summary)
                    tb.log_scalars(step, last_metrics)
                    self.metrics.reset()
                if step % self.config.save_every_steps == 0 or step == self.config.max_steps:
                    self.save_checkpoint(step)
        finally:
            tb.close()
        return last_metrics
