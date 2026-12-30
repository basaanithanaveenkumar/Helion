"""Unit tests for DepthDistillTrainer."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from helion.nn.models.llm.elr_looped_lm import ElrLoopedLM
from helion.training.engine.depth_distill_config import DepthDistillConfig
from helion.training.engine.depth_distill_trainer import DepthDistillTrainer
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer


def _make_tiny_model() -> ElrLoopedLM:
    return ElrLoopedLM(
        vocab_size=32, model_dim=16, num_heads=2, num_kv_heads=2, ffn_hidden_dim=32,
        num_prelude_layers=1, num_core_layers=1, num_coda_layers=1, num_loops=2, max_loops=4,
        d_cond=8, low_rank=4, prelude_use_moe=False, core_use_moe=False, coda_use_moe=False,
        max_seq_len=16,
    )


class _StubLoader:
    def __init__(self, num_batches: int = 8) -> None:
        self._epoch, self._step = 0, 0
        torch.manual_seed(7)
        self._batches = [
            {"input_ids": torch.randint(0, 32, (2, 6)), "labels": torch.randint(0, 32, (2, 6))}
            for _ in range(num_batches)
        ]

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self._epoch, "step": self._step}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._epoch, self._step = int(state.get("epoch", 0)), int(state.get("step", 0))

    def set_epoch(self, epoch: int) -> None:
        self._epoch, self._step = epoch, 0

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        while self._step < len(self._batches):
            batch = self._batches[self._step]
            self._step += 1
            yield batch


def test_depth_distill_trainer_saves_and_resumes_with_schedule(tmp_path: Path) -> None:
    """Saves checkpoints + sidecar + log and resumes cleanly via resume_from and auto_resume."""
    out_dir = tmp_path / "distill"
    cfg = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", lr=1e-2, max_steps=2,
        save_every_steps=1, log_every_steps=1, output_dir=str(out_dir),
        optimizer={"type": "adamw", "lr": 1e-2, "weight_decay": 0.0},
        schedule={"type": "warmup_cosine", "warmup_fraction": 0.5, "min_lr_ratio": 0.1},
        use_gradient_checkpointing=True, checkpoint_every_n_layers=2,
    )
    trainer = DepthDistillTrainer(cfg, _make_tiny_model(), _StubLoader(), device="cpu")
    res = trainer.train()
    assert res["final_step"] == 2
    for fname in ("step_0000002.pt", "latest.pt", "resolved_config.yaml",
                  "dataloader_state.json", "train.log"):
        assert (out_dir / fname).is_file()
    assert trainer.model.use_gradient_checkpointing is True  # type: ignore[attr-defined]
    assert trainer.model.checkpoint_every_n_layers == 2  # type: ignore[attr-defined]
    assert trainer.scheduler.last_step == 1
    cfg_r = cfg.model_copy(update={"max_steps": 4, "resume_from": str(out_dir / "latest.pt")})
    loader_r = _StubLoader()
    tr_r = DepthDistillTrainer(cfg_r, _make_tiny_model(), loader_r, "cpu")
    assert tr_r.train()["final_step"] == 4
    assert tr_r.scheduler.last_step == 3
    assert tr_r.optimizer.param_groups[0]["lr"] < 1e-2
    assert loader_r.state_dict()["step"] == 4
    cfg_a = cfg.model_copy(update={"max_steps": 5, "auto_resume": True})
    loader_a = _StubLoader()
    assert DepthDistillTrainer(cfg_a, _make_tiny_model(), loader_a, "cpu").train()["final_step"] == 5  # noqa: E501
    assert loader_a.state_dict()["step"] == 5


def test_depth_distill_trainer_adamw_8bit_schedule(tmp_path: Path) -> None:
    """Registry optimizer adamw_8bit builds cleanly and decays LR across warmup+cosine."""
    cfg_8bit = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", max_steps=4,
        output_dir=str(tmp_path / "distill_8bit"),
        optimizer={"type": "adamw_8bit", "lr": 1e-2, "weight_decay": 0.0},
        schedule={"type": "warmup_cosine", "warmup_fraction": 0.5, "min_lr_ratio": 0.1},
    )
    trainer = DepthDistillTrainer(cfg_8bit, _make_tiny_model(), _StubLoader(), device="cpu")
    trainer.train()
    assert trainer.optimizer.param_groups[0]["lr"] < 1e-2


def test_depth_distill_trainer_loads_init_from_before_fp8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """init_from loads weights prior to TorchTitanFp8Preparer.prepare."""
    init_model = _make_tiny_model()
    with torch.no_grad():
        init_model.embedding.weight.fill_(0.25)
    init_path = tmp_path / "init.pt"
    torch.save({"model": init_model.state_dict()}, init_path)
    observed: dict[str, float] = {}

    def _spy(
        cls: type[TorchTitanFp8Preparer], model: nn.Module, config: TorchTitanFp8Config,
        convert_fn: Any = None,
    ) -> nn.Module:
        del cls, config, convert_fn
        observed["embed_mean"] = float(model.embedding.weight.detach().mean().item())  # type: ignore[operator,union-attr]
        return model

    monkeypatch.setattr(TorchTitanFp8Preparer, "prepare", classmethod(_spy))
    cfg = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", max_steps=2,
        init_from=str(init_path), output_dir=str(tmp_path / "fp8_init"),
        torch_titan_fp8=TorchTitanFp8Config(enabled=True, regional_compile=True),
    )
    DepthDistillTrainer(cfg, _make_tiny_model(), _StubLoader(), device="cpu")
    assert observed["embed_mean"] == pytest.approx(0.25, abs=1e-6)


def test_depth_distill_trainer_detaches_port_hooks_once(tmp_path: Path) -> None:
    """PortValidator hooks are detached exactly once after step 1."""

    class _HookedStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = _make_tiny_model()
            self.detached_calls = 0

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner(*args, **kwargs)

        def detach_port_hooks(self) -> int:
            self.detached_calls += 1
            return 4

    stub = _HookedStub()
    cfg = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", max_steps=2,
        output_dir=str(tmp_path / "hook_detach"),
    )
    DepthDistillTrainer(cfg, stub, _StubLoader(), device="cpu").train()
    assert stub.detached_calls == 1


def test_depth_distill_trainer_raises_on_empty_loader_and_aborted_step(tmp_path: Path) -> None:
    """Empty loader raises RuntimeError; mid-step failure propagates without skewed save."""
    cfg_empty = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", max_steps=2,
        output_dir=str(tmp_path / "empty"),
    )
    with pytest.raises(RuntimeError, match="zero batches"):
        DepthDistillTrainer(cfg_empty, _make_tiny_model(), _StubLoader(0), device="cpu").train()

    out_dir = tmp_path / "abort"
    cfg_abort = DepthDistillConfig(
        student_loops=1, teacher_loops=2, precision="fp32", max_steps=3,
        save_every_steps=10, output_dir=str(out_dir),
    )
    trainer = DepthDistillTrainer(cfg_abort, _make_tiny_model(), _StubLoader(), device="cpu")
    orig_run = trainer.runner.run_step
    calls = 0

    def _boom_on_step_2(batches: Any) -> dict[str, float]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated step 2 crash")
        return orig_run(batches)

    trainer.runner.run_step = _boom_on_step_2  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated step 2 crash"):
        trainer.train()
    assert not (out_dir / "latest.pt").exists()
