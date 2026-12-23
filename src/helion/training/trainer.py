"""Lean mixed-precision pretraining Trainer for HelionLM."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor

from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.evaluation.validator import Validator
from helion.logging_utils.console_logger import ConsoleLogger
from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.metric_suite import MetricSuite
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.training.adam_w_builder import AdamWBuilder
from helion.training.checkpoint_manager import CheckpointManager
from helion.training.rng_state import RngState
from helion.training.step_runner import StepRunner
from helion.training.train_config import TrainConfig
from helion.training.warmup_cosine import WarmupCosine
from helion.visualization.attention_map_plot import AttentionMapPlot
from helion.visualization.gradient_flow_plot import GradientFlowPlot
from helion.visualization.training_curves_plot import TrainingCurvesPlot


class Trainer:
    """Mixed-precision (bf16 default / fp16 / fp32) trainer with resume, metrics, and probes."""

    def __init__(
        self,
        config: TrainConfig,
        model: nn.Module,
        train_loader: PretrainLoader,
        val_loader: PretrainLoader | None = None,
        metric_suite: MetricSuite | None = None,
        device: torch.device | str | None = None,
        domain_names: dict[int, str] | None = None,
    ) -> None:
        """Initialize optimizer, schedule, step runner, loggers, and checkpoint manager."""
        self.config = config
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        RngState.seed_all(config.seed)
        self.model = model.to(self.device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.domain_names = domain_names or self._infer_domain_names(train_loader)
        self.optimizer = AdamWBuilder(config.lr, config.weight_decay).build(self.model)
        self.scheduler = WarmupCosine(
            config.lr, config.max_steps, config.warmup_fraction, config.min_lr_ratio
        )
        self.metric_suite = metric_suite or self._default_metric_suite(config.metrics_config)
        self.ckpt_manager = CheckpointManager(self.output_dir, best_metrics=config.best_metrics)
        self.validator = Validator()
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.step_runner = StepRunner(
            config, self.model, self.optimizer, self.scheduler,
            self.device, self.domain_names, n_params,
        )

    def _infer_domain_names(self, loader: PretrainLoader) -> dict[int, str]:
        manifest = getattr(loader.dataset, "manifest", None)
        if isinstance(manifest, dict) and isinstance(manifest.get("domain_map"), dict):
            return {int(v): str(k) for k, v in manifest["domain_map"].items()}
        return {}

    def _default_metric_suite(self, path: str) -> MetricSuite:
        cfg_path = Path(path)
        if cfg_path.is_file():
            return MetricSuite.from_yaml(cfg_path)
        defaults = [
            ("bits_per_byte", True), ("perplexity", False), ("next_token_error_rate", False),
            ("gradient_norm", True), ("non_finite_count", True),
            ("throughput", True), ("peak_memory", True),
        ]
        return MetricSuite([
            {"type": name, "log_console": con, "log_tensorboard": True} for name, con in defaults
        ])

    def _next_batch(self, state: dict[str, Any]) -> dict[str, Tensor]:
        it: Iterator[dict[str, Tensor]] | None = state["iter"]
        while True:
            if it is None:
                it = iter(self.train_loader)
                state["iter"] = it
            try:
                return next(it)
            except StopIteration:
                self.train_loader.set_epoch(self.train_loader.state_dict()["epoch"] + 1)
                it = iter(self.train_loader)
                state["iter"] = it

    def _build_state(self, step: int) -> dict[str, Any]:
        return {
            "step": step, "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "loader": self.train_loader.state_dict(), "rng": RngState.capture(),
        }

    def _restore(self, resume_path: str | Path) -> int:
        ckpt = self.ckpt_manager.load(resume_path, map_location=str(self.device))
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if "loader" in ckpt:
            self.train_loader.load_state_dict(ckpt["loader"])
        RngState.restore(ckpt.get("rng"))
        return int(ckpt.get("step", 0))

    def _render_plots(
        self, steps: list[int], losses: list[float], val_steps: list[int],
        val_losses: list[float], grad_norms: dict[str, float], attn: Tensor | None,
    ) -> None:
        plots = self.output_dir / "plots"
        if grad_norms:
            GradientFlowPlot().render(grad_norms, plots / "gradient_flow.png")
        if steps and losses:
            TrainingCurvesPlot().render(
                steps, losses, plots / "training_curves.png", val_steps or None, val_losses or None
            )
        if attn is not None and attn.ndim >= 2:
            AttentionMapPlot().render(attn, plots / "attention_map.png")

    def _maybe_validate(
        self, step: int, console: ConsoleLogger, tb: TensorBoardLogger
    ) -> dict[str, float] | None:
        if self.val_loader is None or (
            step % self.config.eval_every_steps != 0 and step != self.config.max_steps
        ):
            return None
        self.val_loader.set_epoch(0)
        val_m = self.validator.evaluate(
            self.model, self.val_loader, self.device, self.config.precision, self.domain_names
        )
        if val_m:
            console.log_scalars(step, val_m)
            tb.log_scalars(step, val_m)
            self.ckpt_manager.update_best(val_m, step, self._build_state(step))
        return val_m or None

    def _run_loop(
        self, start_step: int, console: ConsoleLogger, tb: TensorBoardLogger
    ) -> dict[str, Any]:
        steps, losses, val_steps, val_losses = [], [], [], []
        val_history: list[dict[str, float]] = []
        loader_state: dict[str, Any] = {"iter": None}
        last_grads: dict[str, float] = {}
        last_attn: Tensor | None = None
        final_step = start_step
        for step in range(start_step + 1, self.config.max_steps + 1):
            final_step = step
            loss_val, batch_out, probe_res, attn = self.step_runner.run_step(
                step, lambda: self._next_batch(loader_state),
                lambda: self.train_loader.last_wait_seconds, step == start_step + 1,
            )
            steps.append(step)
            losses.append(loss_val)
            last_grads = probe_res.get("param_norms") or last_grads
            last_attn = attn.detach().cpu() if attn is not None else last_attn
            self.metric_suite.update(batch_out)
            con_s, tb_s = self.metric_suite.collect(step)
            if con_s:
                console.log_scalars(step, con_s)
            if tb_s:
                tb.log_scalars(step, tb_s)
            if (val_m := self._maybe_validate(step, console, tb)) is not None:
                val_history.append(val_m)
                val_steps.append(step)
                val_losses.append(val_m["val/loss"])
            if step % self.config.save_every_steps == 0 or step == self.config.max_steps:
                self.ckpt_manager.save_step(
                    step, self._build_state(step), self.config.model_dump(by_alias=True)
                )
        self._render_plots(steps, losses, val_steps, val_losses, last_grads, last_attn)
        return {
            "final_step": final_step, "loss_history": losses,
            "val_history": val_history, "ckpt_dir": str(self.output_dir),
        }

    def train(self) -> dict[str, Any]:
        """Run training and return ``{"final_step", "loss_history", "val_history", "ckpt_dir"}``."""
        configure_logging(self.output_dir)
        console, tb = ConsoleLogger("train"), TensorBoardLogger(self.output_dir / "tb")
        self.metric_suite.start()
        start_step = self._restore(self.config.resume_from) if self.config.resume_from else 0
        logger.info(f"Starting Helion training from step {start_step} to {self.config.max_steps}.")
        try:
            return self._run_loop(start_step, console, tb)
        finally:
            self.metric_suite.close()
            tb.close()
