"""Production trainer for depth distillation with checkpointing, schedules, and FP8 prep."""

import signal
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor

import helion.training.optimizers  # noqa: F401
import helion.training.schedules  # noqa: F401
from helion.core.registry import OPTIMIZERS, SCHEDULES
from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.training.checkpointing.checkpoint_manager import CheckpointManager
from helion.training.checkpointing.dataloader_state_store import DataloaderStateStore
from helion.training.checkpointing.rng_state import RngState
from helion.training.engine.depth_distill_config import DepthDistillConfig
from helion.training.engine.depth_distill_runner import DepthDistillRunner
from helion.training.engine.model_preparer import ModelPreparer
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer


class DepthDistillTrainer:
    """Orchestrates depth distillation with registry optimizers, schedules, and checkpoints."""

    def __init__(
        self, config: DepthDistillConfig, model: nn.Module, train_loader: Any,
        device: torch.device | str | None = None,
    ) -> None:
        """Prepare model (weights -> checkpointing -> FP8), optimizer, schedule, and stores."""
        self.config, self.train_loader = config, train_loader
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))  # noqa: E501
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        RngState.seed_all(config.seed)
        self.ckpt_manager, self.dataloader_state_store = CheckpointManager(self.output_dir), DataloaderStateStore(self.output_dir)  # noqa: E501
        has_latest = config.auto_resume and self.ckpt_manager.latest_path() is not None
        if config.init_from and not (config.resume_from or has_latest):
            self._load_init_weights(model, config.init_from)
        self.model = ModelPreparer.prepare(model, config, self.device)
        if config.torch_titan_fp8.enabled:
            self.model = TorchTitanFp8Preparer.prepare(self.model, config.torch_titan_fp8)
            if config.use_compile and not config.torch_titan_fp8.regional_compile:
                ModelPreparer._apply_compile(self.model)
        self.optimizer, self.scheduler = self._init_opt_and_schedule(config)
        self.runner = DepthDistillRunner(config, self.model, self.optimizer, self.device)

    @staticmethod
    def _load_init_weights(model: nn.Module, init_path: str | Path) -> None:
        """Load initial weights on CPU prior to precision/FP8 conversion."""
        path = Path(init_path)
        if not path.is_file():
            raise FileNotFoundError(f"init_from checkpoint not found: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(state)

    def _init_opt_and_schedule(self, config: DepthDistillConfig) -> tuple[Any, Any]:
        """Build optimizer and LR scheduler from registries with config defaults."""
        opt_cfg = dict(config.optimizer) if config.optimizer else {
            "type": "adamw", "lr": config.lr, "weight_decay": config.weight_decay,
        }
        base_lr = opt_cfg.get("lr", config.lr)
        sched_cfg = dict(config.schedule) if config.schedule else {
            "type": "warmup_cosine", "base_lr": base_lr, "total_steps": config.max_steps,
            "warmup_fraction": config.warmup_fraction, "min_lr_ratio": config.min_lr_ratio,
        }
        if sched_cfg.get("type") in ("warmup_cosine", "wsd"):
            sched_cfg.setdefault("base_lr", base_lr)
            sched_cfg["total_steps"] = config.max_steps
        return OPTIMIZERS.build(opt_cfg).build(self.model), SCHEDULES.build(sched_cfg)

    def _next_batch(self, state: dict[str, Any]) -> dict[str, Tensor]:
        """Fetch next batch from ``train_loader``, rolling epochs on ``StopIteration``."""
        retries = 0
        while True:
            if state["iter"] is None:
                state["iter"] = iter(self.train_loader)
            try:
                return next(state["iter"])
            except StopIteration as exc:
                retries += 1
                if retries >= 2:
                    raise RuntimeError("train_loader yielded zero batches.") from exc
                if hasattr(self.train_loader, "set_epoch"):
                    cur_epoch = int(self.train_loader.state_dict().get("epoch", 0))
                    self.train_loader.set_epoch(cur_epoch + 1)
                state["iter"] = iter(self.train_loader)

    def _build_state(self, step: int) -> dict[str, Any]:
        """Snapshot model, optimizer, scheduler, loader, and RNG states."""
        loader_state = self.train_loader.state_dict() if hasattr(self.train_loader, "state_dict") else {}  # noqa: E501
        return {
            "step": step, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),  # noqa: E501
            "scheduler": self.scheduler.state_dict(), "loader": loader_state, "rng": RngState.capture(),  # noqa: E501
        }

    def _save_step_checkpoint(self, step: int) -> None:
        """Persist step checkpoint, hardlinked ``latest.pt``, and dataloader sidecar."""
        state = self._build_state(step)
        self.ckpt_manager.save_step(step, state, self.config.model_dump(by_alias=True))
        self.dataloader_state_store.save(
            latest_step=step, loader_state=state["loader"], latest_checkpoint="latest.pt",
        )

    def _restore(self, resume_path: str | Path) -> int:
        """Restore model, optimizer, scheduler, loader sidecar, and RNG state."""
        ckpt = self.ckpt_manager.load(resume_path, map_location=str(self.device))
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        ckpt_step, sidecar = int(ckpt.get("step", 0)), self.dataloader_state_store.load()
        if hasattr(self.train_loader, "load_state_dict"):
            if sidecar is not None and int(sidecar.get("latest_step", -1)) == ckpt_step:
                self.train_loader.load_state_dict(self.dataloader_state_store.to_loader_state(sidecar))  # noqa: E501
            elif "loader" in ckpt:
                self.train_loader.load_state_dict(ckpt["loader"])
        RngState.restore(ckpt.get("rng"))
        return ckpt_step

    @staticmethod
    def _format_metrics(step: int, metrics: dict[str, float]) -> str:
        return f"step={step} " + " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))

    def _install_signal_handlers(self, flags: dict[str, bool]) -> dict[int, Any]:
        prev: dict[int, Any] = {}
        if threading.current_thread() is not threading.main_thread():
            return prev

        def _on_signal(signum: int, _frame: Any) -> None:
            flags["save"] = True
            flags["stop"] = flags["stop"] or signum in (signal.SIGTERM, signal.SIGINT)

        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            prev[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        return prev

    def _run_loop(self, start_step: int, tb: TensorBoardLogger) -> dict[str, Any]:
        """Run distillation steps with LR scheduling, port-hook detach, and safe checkpointing."""
        loader_state, flags = {"iter": None}, {"save": False, "stop": False}
        prev_handlers = self._install_signal_handlers(flags)
        final_step, last_saved, history, step_aborted = start_step, start_step, [], False
        try:
            for step in range(start_step + 1, self.config.max_steps + 1):
                step_aborted = True
                self.scheduler.step(self.optimizer, step - 1)
                batches = [self._next_batch(loader_state) for _ in range(self.config.grad_accum_steps)]  # noqa: E501
                metrics = self.runner.run_step(batches)
                if step == start_step + 1 and hasattr(self.model, "detach_port_hooks"):
                    if (detached := int(self.model.detach_port_hooks())) > 0:  # type: ignore[operator]
                        logger.info("Detached {} PortValidator hooks after step {}.", detached, step)  # noqa: E501
                final_step, step_aborted = step, False
                history.append(metrics["loss"])
                if step == start_step + 1 or step % self.config.log_every_steps == 0 or step == self.config.max_steps:  # noqa: E501
                    logger.info(self._format_metrics(step, metrics))
                    tb.log_scalars(step, metrics)
                due = step % self.config.save_every_steps == 0 or step == self.config.max_steps
                if flags["save"] or due:
                    flags["save"] = False
                    self._save_step_checkpoint(step)
                    last_saved = step
                    if flags["stop"]:
                        logger.warning("Saved checkpoint at step {} before shutdown.", step)
                        break
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
            if final_step > last_saved and not step_aborted:
                try:
                    self._save_step_checkpoint(final_step)
                except Exception as exc:
                    logger.warning("Final checkpoint save failed at step {}: {}", final_step, exc)
        return {"final_step": final_step, "loss_history": history, "ckpt_dir": str(self.output_dir)}

    def train(self) -> dict[str, Any]:
        """Configure logging, optionally resume, execute distillation, and persist outputs."""
        configure_logging(self.output_dir)
        start_step, latest = 0, self.ckpt_manager.latest_path()
        if self.config.resume_from:
            start_step = self._restore(self.config.resume_from)
        elif self.config.auto_resume and latest is not None:
            logger.info("Auto-resuming depth distillation from '{}'.", latest)
            start_step = self._restore(latest)
        purge = start_step if start_step > 0 else None
        tb = TensorBoardLogger(self.output_dir / "tb", purge_step=purge, latest_tag=True)
        logger.info(
            "Starting depth distillation: step {} -> {} (student={} teacher={}) -> {}",
            start_step, self.config.max_steps, self.config.student_loops, self.config.teacher_loops, self.output_dir,  # noqa: E501
        )
        try:
            return self._run_loop(start_step, tb)
        finally:
            tb.close()
