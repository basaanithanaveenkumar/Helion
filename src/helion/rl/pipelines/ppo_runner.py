"""End-to-end online PPO training loop with rollouts, rewards, logging, and checkpoints."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.optim import Optimizer

from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.metrics.quality.ppo_metrics import PpoMetrics
from helion.nn.blocks.heads.value_head import ValueHead
from helion.rl.config.ppo_config import PpoConfig
from helion.rl.pipelines.ppo_step import PpoStep
from helion.rl.policies.rollout_sampler import RolloutSampler

RewardFn = Callable[[Tensor, int, list[str]], Tensor]


class PpoRunner:
    """Orchestrates online rollout generation, reward assignment, PPO updates, and checkpoints."""

    def __init__(
        self,
        config: PpoConfig,
        model: nn.Module,
        value_head: ValueHead,
        optimizer: Optimizer,
        reward_fn: RewardFn,
        sampler: RolloutSampler | None = None,
        ref_model: nn.Module | None = None,
        hidden_fn: Callable[[Tensor], Tensor] | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Bind PPO config, actor/critic modules, optimizer, reward function, and sampler."""
        self.config = config
        self.model = model
        self.value_head = value_head
        self.optimizer = optimizer
        self.reward_fn = reward_fn
        self.output_dir = Path(config.output_dir)
        self.sampler = sampler or RolloutSampler(
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
        )
        self.step_runner = PpoStep(
            config=config,
            model=model,
            value_head=value_head,
            optimizer=optimizer,
            ref_model=ref_model,
            hidden_fn=hidden_fn,
            device=device,
        )
        self.metrics = PpoMetrics()
        self.global_step = 0

    def save_checkpoint(self, step: int) -> Path:
        """Save policy, critic ``value_head``, optimizer, step, and config to disk."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "step": int(step),
            "model": self.model.state_dict(),
            "value_head": self.value_head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config.model_dump(by_alias=True),
        }
        ckpt_path = self.output_dir / f"step_{step:06d}.pt"
        latest_path = self.output_dir / "latest.pt"
        torch.save(payload, ckpt_path)
        torch.save(payload, latest_path)
        logger.info("Saved PPO checkpoint at step {} -> {}", step, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore policy, critic ``value_head``, optimizer, and ``global_step``."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model"])
        self.value_head.load_state_dict(payload["value_head"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.global_step = int(payload["step"])
        logger.info("Resumed PPO checkpoint from {} at step {}", ckpt_path, self.global_step)
        return self.global_step

    @staticmethod
    def _build_terminal_rewards(
        scores: Tensor, response_mask: Tensor
    ) -> Tensor:
        """Place each scalar outcome reward at the final active response token position."""
        batch_size, seq_len = response_mask.shape
        token_rewards = torch.zeros(
            (batch_size, seq_len), dtype=torch.float32, device=response_mask.device
        )  # (B, T-1)
        for row in range(batch_size):
            active_idx = torch.nonzero(response_mask[row] > 0, as_tuple=False).squeeze(-1)
            if active_idx.numel() > 0:
                last_pos = int(active_idx[-1].item())
                token_rewards[row, last_pos] = float(scores[row].item())
        return token_rewards

    @staticmethod
    def _next_item(
        iterator: Iterator[dict[str, Any]], source: Iterable[dict[str, Any]]
    ) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
        """Yield the next prompt batch, cycling finite iterables cleanly."""
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(source)
            return next(iterator), iterator

    def train(
        self,
        prompt_batches: Iterable[dict[str, Any]],
        resume_from: str | Path | None = None,
    ) -> dict[str, float]:
        """Run online PPO up to ``config.max_steps`` with ``train.log`` and TensorBoard."""
        configure_logging(self.output_dir)
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        tb = TensorBoardLogger(self.output_dir / "tb")
        batch_iter = iter(prompt_batches)
        last_metrics: dict[str, float] = {}
        try:
            for step in range(self.global_step + 1, self.config.max_steps + 1):
                item, batch_iter = self._next_item(batch_iter, prompt_batches)
                prompt_ids: Tensor = item["prompt_ids"]
                targets: list[str] = list(item.get("targets", [""] * prompt_ids.shape[0]))
                rollout = self.sampler.sample(self.model, prompt_ids, num_samples=1)
                scores = self.reward_fn(rollout["sequences"], int(rollout["prompt_len"].item()), targets)  # noqa: E501
                if scores.ndim == 2:
                    token_rewards = scores
                else:
                    token_rewards = self._build_terminal_rewards(scores, rollout["response_mask"])
                step_out = self.step_runner.run_step(
                    sequences=rollout["sequences"],
                    response_mask=rollout["response_mask"],
                    old_log_probs=rollout["old_log_probs"],
                    token_rewards=token_rewards,
                )
                self.global_step = step
                self.metrics.update(step_out)
                if step == 1 or step % self.config.log_every_steps == 0 or step == self.config.max_steps:  # noqa: E501
                    last_metrics = self.metrics.compute()
                    summary = " ".join(f"{k}={v:.4f}" for k, v in sorted(last_metrics.items()))
                    logger.info("[ppo] step={} {}", step, summary)
                    tb.log_scalars(step, last_metrics)
                    self.metrics.reset()
                if step % self.config.save_every_steps == 0 or step == self.config.max_steps:
                    self.save_checkpoint(step)
        finally:
            tb.close()
        return last_metrics
