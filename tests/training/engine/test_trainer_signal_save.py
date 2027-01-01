"""Unit tests for graceful SIGUSR1 / SIGTERM checkpointing and HF push in Trainer."""

from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


class _TinyLm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.lm_head(self.embed(input_ids))}


class _StubLoader:
    def __init__(self) -> None:
        self.last_wait_seconds = 0.0
        self.dataset = type("_Ds", (), {"manifest": None})()

    def __iter__(self):
        while True:
            x = torch.randint(0, 16, (1, 4))
            yield {"input_ids": x, "labels": x, "num_bytes": torch.tensor([4])}

    def state_dict(self) -> dict[str, int]:
        return {"epoch": 0, "step": 0}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def set_epoch(self, epoch: int) -> None:
        return None


def test_trainer_sigterm_saves_checkpoint_and_stops_cleanly(tmp_path: Path) -> None:
    """SIGTERM saves a checkpoint at the current step, stops early, and triggers final HF push."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=5,
        save_every_steps=100,
        eval_every_steps=100,
        batch_size=1,
        grad_accum_steps=1,
        seq_len=4,
        strict_grad_flow=False,
        output_dir=str(tmp_path / "sigterm_run"),
    )
    trainer = Trainer(cfg, _TinyLm(), _StubLoader(), device="cpu")
    orig_run_step = trainer.step_runner.run_step
    pushed: list[bool] = []
    trainer.hf_syncer.stop = lambda final_push=True, join_timeout=5.0: pushed.append(final_push)  # type: ignore[method-assign]

    def _run_and_signal(step: int, *args: Any, **kwargs: Any) -> Any:
        out = orig_run_step(step, *args, **kwargs)
        if step == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return out

    trainer.step_runner.run_step = _run_and_signal  # type: ignore[method-assign]
    result = trainer.train()
    assert result["final_step"] == 2
    assert (tmp_path / "sigterm_run" / "latest.pt").is_file()
    assert pushed == [True]


def test_trainer_sigusr1_saves_checkpoint_and_continues(tmp_path: Path) -> None:
    """SIGUSR1 saves an on-demand checkpoint and triggers HF push without stopping training."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=4,
        save_every_steps=100,
        eval_every_steps=100,
        batch_size=1,
        grad_accum_steps=1,
        seq_len=4,
        strict_grad_flow=False,
        output_dir=str(tmp_path / "sigusr1_run"),
    )
    trainer = Trainer(cfg, _TinyLm(), _StubLoader(), device="cpu")
    orig_run_step = trainer.step_runner.run_step
    triggered: list[int] = []
    trainer.hf_syncer.trigger_push = lambda: (triggered.append(1) or True)  # type: ignore[method-assign]

    def _run_and_signal(step: int, *args: Any, **kwargs: Any) -> Any:
        out = orig_run_step(step, *args, **kwargs)
        if step == 2:
            os.kill(os.getpid(), signal.SIGUSR1)
        return out

    trainer.step_runner.run_step = _run_and_signal  # type: ignore[method-assign]
    result = trainer.train()
    assert result["final_step"] == 4
    assert (tmp_path / "sigusr1_run" / "latest.pt").is_file()
    saved = list((tmp_path / "sigusr1_run").glob("step_*.pt"))
    assert len(saved) == 2  # step 2 (SIGUSR1) and step 4 (final)
    assert triggered == [1, 1]  # step 2 (SIGUSR1) and step 4 (scheduled final save)


def test_trainer_eof_saves_final_checkpoint_and_pushes_hf(tmp_path: Path) -> None:
    """Streaming StopIteration saves final_step checkpoint and triggers final HF push."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        save_every_steps=100,
        eval_every_steps=100,
        batch_size=1,
        grad_accum_steps=1,
        seq_len=4,
        strict_grad_flow=False,
        output_dir=str(tmp_path / "eof_run"),
    )
    trainer = Trainer(cfg, _TinyLm(), _StubLoader(), device="cpu")
    orig_run_step = trainer.step_runner.run_step
    pushed: list[bool] = []
    trainer.hf_syncer.stop = lambda final_push=True, join_timeout=5.0: pushed.append(final_push)  # type: ignore[method-assign]

    def _run_until_eof(step: int, *args: Any, **kwargs: Any) -> Any:
        if step == 3:
            raise StopIteration
        return orig_run_step(step, *args, **kwargs)

    trainer.step_runner.run_step = _run_until_eof  # type: ignore[method-assign]
    result = trainer.train()
    assert result["final_step"] == 2
    assert (tmp_path / "eof_run" / "latest.pt").is_file()
    assert pushed == [True]
