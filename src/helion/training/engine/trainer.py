"""Lean mixed-precision pretraining Trainer for HelionLM."""

import re
import signal
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from loguru import logger
from torch import Tensor

from helion.core.registry import OPTIMIZERS, SCHEDULES
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.evaluation.validator import Validator
from helion.logging_utils.console_logger import ConsoleLogger
from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.logging_config import LoggingConfig
from helion.logging_utils.metric_suite import MetricSuite
from helion.logging_utils.model_summary_logger import ModelSummaryLogger
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.training.checkpointing.checkpoint_manager import CheckpointManager
from helion.training.checkpointing.dataloader_state_store import DataloaderStateStore
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.checkpointing.rng_state import RngState
from helion.training.checkpointing.stage_init_loader import StageInitLoader
from helion.training.engine.fp8_diagnostics import Fp8Diagnostics
from helion.training.engine.hf_run_syncer import HfRunSyncer
from helion.training.engine.histogram_watcher import HistogramWatcher
from helion.training.engine.model_preparer import ModelPreparer
from helion.training.engine.new_param_warmup_scheduler import NewParamWarmupScheduler
from helion.training.engine.progressive_layer_scheduler import ProgressiveLayerScheduler
from helion.training.engine.run_config_snapshotter import RunConfigSnapshotter
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers import (  # noqa: F401
    AdamW8BitBuilder,
    AdamWBuilder,
    GrokfastAdamWBuilder,
    Muon8BitBuilder,
    MuonBuilder,
)
from helion.training.schedules import WarmupCosine  # noqa: F401
from helion.visualization.attention_map_plot import AttentionMapPlot
from helion.visualization.gradient_flow_plot import GradientFlowPlot
from helion.visualization.training_curves_plot import TrainingCurvesPlot


class Trainer:
    """Mixed-precision (bf16 default / fp16 / fp32) trainer with resume, metrics, and probes."""

    def _init_opt_and_schedule(self, config: TrainConfig) -> tuple[Any, Any]:
        opt_cfg = dict(config.optimizer) if config.optimizer else {
            "type": "adamw", "lr": config.lr, "weight_decay": config.weight_decay,
        }
        sched_cfg = dict(config.schedule) if config.schedule else {
            "type": "warmup_cosine", "base_lr": opt_cfg.get("lr", config.lr),
            "total_steps": self.total_steps, "warmup_fraction": config.warmup_fraction,
            "min_lr_ratio": config.min_lr_ratio,
        }
        if sched_cfg.get("type") in ("warmup_cosine", "wsd"):
            sched_cfg.setdefault("base_lr", opt_cfg.get("lr", config.lr))
            sched_cfg["total_steps"] = self.total_steps
        return OPTIMIZERS.build(opt_cfg).build(self.model), SCHEDULES.build(sched_cfg)

    def _infer_dataset_unique_tokens(self, loader: PretrainLoader) -> int | None:
        manifest = getattr(loader.dataset, "manifest", None)
        if isinstance(manifest, dict) and isinstance(manifest.get("per_domain_tokens"), dict):
            return sum(int(v) for v in manifest["per_domain_tokens"].values())
        if hasattr(loader.dataset, "__len__"):
            return len(loader.dataset) * self.config.seq_len
        return None

    def _resolve_total_steps(self, config: TrainConfig, loader: PretrainLoader) -> int | None:
        if config.num_epochs is not None and hasattr(loader, "__len__"):
            steps_per_epoch = max(1, len(loader) // max(1, config.grad_accum_steps))
            return max(1, int(round(config.num_epochs * steps_per_epoch)))
        return config.max_steps

    def __init__(
        self, config: TrainConfig, model: nn.Module, train_loader: PretrainLoader,
        val_loader: PretrainLoader | None = None, metric_suite: MetricSuite | None = None,
        device: torch.device | str | None = None, domain_names: dict[int, str] | None = None,
    ) -> None:
        """Initialize optimizer, schedule, step runner, loggers, and checkpoint manager."""
        self.config = config
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.output_dir = self._resolve_output_dir(config)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        RngState.seed_all(config.seed)
        self.model = ModelPreparer.prepare(model, config, self.device)
        if config.torch_titan_fp8.enabled:
            self.model = TorchTitanFp8Preparer.prepare(self.model, config.torch_titan_fp8)
            if config.use_compile and not config.torch_titan_fp8.regional_compile:
                ModelPreparer._apply_compile(self.model)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.domain_names = (
            domain_names
            or self._infer_domain_names(train_loader)
            or (self._infer_domain_names(val_loader) if val_loader is not None else {})
        )
        self.total_steps = self._resolve_total_steps(config, train_loader)
        self._stop_on_stream_eof = config.num_epochs is not None and not hasattr(
            train_loader, "__len__"
        )
        self._stream_epochs_done = 0
        self._cooldown_started = False
        self.dataset_unique_tokens = self._infer_dataset_unique_tokens(train_loader)
        self.optimizer, self.scheduler = self._init_opt_and_schedule(config)
        self.metric_suite = metric_suite or self._default_metric_suite(config.metrics_config)
        self.ckpt_manager = CheckpointManager(self.output_dir, best_metrics=config.best_metrics)
        self.dataloader_state_store = DataloaderStateStore(self.output_dir)
        self.validator = Validator()
        self.progressive_scheduler: ProgressiveLayerScheduler | None = (
            ProgressiveLayerScheduler(self.model, config.progressive_layer_training)
            if config.progressive_layer_training.enabled
            else None
        )
        self.new_param_warmup: NewParamWarmupScheduler | None = None
        self._checkpoint_load_summary: dict[str, Any] | None = None
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.histogram_watcher: HistogramWatcher | None = (
            HistogramWatcher(self.model, every_n_steps=config.histogram_every_steps)
            if config.histogram_every_steps > 0
            else None
        )
        self.hf_syncer = HfRunSyncer(self.output_dir, config.hf_sync)
        self.step_runner = StepRunner(
            config, self.model, self.optimizer, self.scheduler,
            self.device, self.domain_names, n_params, total_steps=self.total_steps,
            histogram_watcher=self.histogram_watcher,
        )

    @staticmethod
    def _resolve_output_dir(config: TrainConfig) -> Path:
        """Append ``_YYYYMMDD_HHMMSS`` for fresh runs when ``timestamp_output_dir`` is True."""
        base = Path(config.output_dir)
        if not config.timestamp_output_dir or config.resume_from is not None:
            return base
        if re.search(r"_\d{8}_\d{6}$", base.name):
            return base
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return base.parent / f"{base.name}_{stamp}"

    def _infer_domain_names(self, loader: PretrainLoader) -> dict[int, str]:
        manifest = getattr(loader.dataset, "manifest", None)
        dmap = manifest.get("domain_map") if isinstance(manifest, dict) else None
        return {int(v): str(k) for k, v in dmap.items()} if isinstance(dmap, dict) else {}

    def _default_metric_suite(self, path: str) -> MetricSuite:
        if (cfg_path := Path(path)).is_file():
            return MetricSuite.from_yaml(cfg_path)
        defaults = [("loss_ce", True), ("bits_per_byte", True), ("perplexity", True),
                    ("gradient_norm", True), ("non_finite_count", True),
                    ("throughput", True), ("peak_memory", True)]
        return MetricSuite([
            {"type": n, "log_console": c, "log_tensorboard": True} for n, c in defaults
        ])

    def _next_batch(self, state: dict[str, Any]) -> dict[str, Tensor]:
        while True:
            if state["iter"] is None:
                state["iter"] = iter(self.train_loader)
            try:
                return next(state["iter"])
            except StopIteration:
                self._stream_epochs_done += 1
                if self._stop_on_stream_eof and self.config.num_epochs is not None:
                    if self._stream_epochs_done >= self.config.num_epochs:
                        raise
                self.train_loader.set_epoch(self.train_loader.state_dict()["epoch"] + 1)
                state["iter"] = iter(self.train_loader)

    def _build_state(self, step: int) -> dict[str, Any]:
        state: dict[str, Any] = {
            "step": step, "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "loader": self.train_loader.state_dict(), "rng": RngState.capture(),
        }
        if self.progressive_scheduler is not None:
            state["progressive_scheduler"] = self.progressive_scheduler.state_dict()
        if self.new_param_warmup is not None:
            state["new_param_warmup"] = self.new_param_warmup.state_dict()
        return state

    def _init_from_checkpoint(self, init_path: str | Path) -> None:
        """Partially load matching weights from ``init_path`` and arm new-param warmup."""
        report = PartialCheckpointLoader.load_from_file(
            self.model, init_path, map_location="cpu"
        )
        self._checkpoint_load_summary = {"mode": "init_from", "path": str(init_path), **report}
        unmatched = PartialCheckpointLoader.unmatched_parameter_names(self.model, report)
        if unmatched and self.config.new_param_warmup_steps > 0:
            self.new_param_warmup = NewParamWarmupScheduler(
                self.model, unmatched, self.config.new_param_warmup_steps
            )
            logger.info(
                "Armed new-param warmup for {} steps on {} unmatched parameters.",
                self.config.new_param_warmup_steps,
                len(unmatched),
            )
        elif unmatched:
            logger.info(
                "Found {} unmatched parameters from init_from; new_param_warmup_steps=0 "
                "(training all parameters immediately).",
                len(unmatched),
            )
        if self.config.init_restore_loader:
            rebased = bool(getattr(self.train_loader, "_helion_rebased_fresh_cache", False))
            StageInitLoader.restore_loader(
                self.train_loader, init_path, rebased_fresh_cache=rebased
            )

    def _restore_new_param_warmup(self, ckpt: dict[str, Any]) -> None:
        """Restore or override saved new-param warmup state based on current config."""
        if "new_param_warmup" not in ckpt:
            return
        if self.config.new_param_warmup_steps > 0:
            self.new_param_warmup = NewParamWarmupScheduler(self.model, [], 0)
            self.new_param_warmup.load_state_dict(ckpt["new_param_warmup"])
            self.new_param_warmup.warmup_steps = int(self.config.new_param_warmup_steps)
            return
        self.new_param_warmup = None
        for param in self.model.parameters():
            param.requires_grad = True
        logger.info(
            "Config new_param_warmup_steps=0 overrides saved warmup state; "
            "training all model parameters immediately."
        )

    @staticmethod
    def _infer_saved_batch_size(resume_path: str | Path) -> int | None:
        """Infer saved ``batch_size`` from sibling ``resolved_config.yaml`` or ``full_config.yaml``."""  # noqa: E501
        ckpt_dir = Path(resume_path).parent
        candidates = (
            (ckpt_dir / "resolved_config.yaml", False),
            (ckpt_dir / "full_config.yaml", True),
        )
        for cfg_path, nested in candidates:
            if not cfg_path.is_file():
                continue
            try:
                raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                continue
            if not isinstance(raw, dict):
                continue
            section = raw.get("training") if nested else raw
            if not isinstance(section, dict):
                continue
            bs = section.get("batch_size")
            if isinstance(bs, int) and not isinstance(bs, bool) and bs >= 1:
                return int(bs)
        return None

    def _restore(self, resume_path: str | Path) -> int:
        ckpt = self.ckpt_manager.load(resume_path, map_location="cpu")
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        ckpt_step = int(ckpt.get("step", 0))
        sidecar = self.dataloader_state_store.load()
        use_sidecar = sidecar is not None and int(sidecar.get("latest_step", -1)) == ckpt_step
        loader_state = (
            dict(self.dataloader_state_store.to_loader_state(sidecar))
            if use_sidecar and sidecar is not None
            else (dict(ckpt["loader"]) if "loader" in ckpt else None)
        )
        if loader_state is not None:
            rebased = bool(getattr(self.train_loader, "_helion_rebased_fresh_cache", False))
            if rebased:
                loader_state["step"] = 0
                logger.info("Rebased resumed loader cursor to step=0 for freshly seeded rolling cache.")  # noqa: E501
            elif "batch_size" not in loader_state and "token_cursor" not in loader_state:
                if (saved_bs := self._infer_saved_batch_size(resume_path)) is not None:
                    loader_state["batch_size"] = saved_bs
            self.train_loader.load_state_dict(loader_state)
            if use_sidecar and sidecar is not None:
                step_val = loader_state.get("step", sidecar.get("loader_step", 0))
                logger.info(
                    "Restored dataloader state from sidecar '{}' (latest_step={}, loader_step={}).",
                    self.dataloader_state_store.path, ckpt_step, step_val,
                )
        if self.progressive_scheduler is not None and "progressive_scheduler" in ckpt:
            self.progressive_scheduler.load_state_dict(ckpt["progressive_scheduler"])
        self._restore_new_param_warmup(ckpt)
        RngState.restore(ckpt.get("rng"))
        self._checkpoint_load_summary = {
            "mode": "resume_from", "path": str(resume_path),
            "matched": sorted(self.model.state_dict().keys()),
            "missing": [], "shape_mismatch": [], "unexpected": [],
        }
        return ckpt_step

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
        due = step % self.config.eval_every_steps == 0 or step == self.total_steps
        if self.val_loader is None or not due:
            return None
        self.val_loader.set_epoch(0)
        is_pure_k1 = (
            self.config.mixed_depth_mode == "warmup_then_sample"
            and self.config.mixed_depth_warmup_fraction >= 1.0
        ) or (
            self.config.mixed_depth_mode == "phase_marker"
            and not (Path(self.config.train_cache_dir) / "phase1.done").is_file()
        )
        if self.config.use_mixed_depth_loops and hasattr(self.model, "max_loops"):
            val_m = self.validator.evaluate_all_loops(
                self.model,
                self.val_loader,
                max_loops=1 if is_pure_k1 else int(self.model.max_loops),
                device=self.device,
                precision=self.config.precision,
                domain_names=self.domain_names,
            )
        else:
            val_m = self.validator.evaluate(
                self.model, self.val_loader, self.device, self.config.precision, self.domain_names
            )
        if val_m:
            console.log_scalars(step, val_m)
            tb.log_scalars(step, val_m)
            saved_best = self.ckpt_manager.update_best(val_m, step, self._build_state(step))
            if saved_best and self.config.hf_sync.push_on_best:
                self.hf_syncer.trigger_push()
        return val_m or None

    def _maybe_trigger_cooldown(self, step: int) -> None:
        """Start WSD cosine cooldown when remaining unconsumed tokens fit in ``cooldown_steps``."""
        cd = self.config.cooldown_steps
        if cd <= 0 or self._cooldown_started or self.total_steps is not None:
            return
        if getattr(self.scheduler, "cooldown_start", None) is not None:
            self._cooldown_started = True
            return
        start_fn = getattr(self.scheduler, "start_cooldown", None)
        ds = getattr(self.train_loader, "dataset", None)
        rem_fn = getattr(ds, "remaining_unconsumed_tokens", None)
        if start_fn is None or rem_fn is None:
            return
        consumed_micro_steps = max(0, step - 1) * self.config.grad_accum_steps
        remaining = rem_fn(consumed_micro_steps)
        if remaining is None:
            return
        tokens_per_opt_step = (
            self.config.batch_size * self.config.grad_accum_steps * self.config.seq_len
        )
        threshold = cd * tokens_per_opt_step
        if remaining > threshold:
            return
        if self.config.save_pre_decay_checkpoint and hasattr(self.train_loader, "state_dict"):
            pre_path = self.ckpt_manager.save_named(
                "pre_decay.pt", max(0, step - 1), self._build_state(max(0, step - 1))
            )
            logger.info(f"Saved pre-decay checkpoint for micro-anneal branching: {pre_path}")
        start_fn(step - 1, cd)
        self._cooldown_started = True
        logger.info(
            f"WSD cooldown triggered at step {step} for {cd} steps "
            f"(remaining={remaining:,} tokens <= threshold={threshold:,})."
        )

    def _save_step_checkpoint(self, step: int) -> None:
        """Persist a step checkpoint, dataloader sidecar state, and notify rolling eviction."""
        state = self._build_state(step)
        if not self.config.save_only_best:
            self.ckpt_manager.save_step(step, state, self.config.model_dump(by_alias=True))
            self.dataloader_state_store.save(
                latest_step=step,
                loader_state=state["loader"],
                latest_checkpoint="latest.pt",
            )
        if hasattr(self.train_loader, "on_checkpoint"):
            cursor = state["loader"].get("step", step + 1)
            self.train_loader.on_checkpoint(int(cursor))

    def _run_loop(
        self, start_step: int, console: ConsoleLogger, tb: TensorBoardLogger,
        fp8_diag: Fp8Diagnostics | None = None,
    ) -> dict[str, Any]:
        steps, losses, val_steps, val_losses, val_history = [], [], [], [], []
        loader_state: dict[str, Any] = {"iter": None}
        last_grads: dict[str, float] = {}
        last_attn, final_step, last_saved_step = None, start_step, start_step
        save_requested, stop_requested = False, False
        prev_handlers: dict[int, Any] = {}

        def _on_signal(signum: int, _frame: Any) -> None:
            nonlocal save_requested, stop_requested
            save_requested = True
            if signum in (signal.SIGTERM, signal.SIGINT):
                stop_requested = True

        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_signal)

        step = start_step
        try:
            while self._stop_on_stream_eof or (
                self.total_steps is not None and step < self.total_steps
            ):
                step += 1
                self._maybe_trigger_cooldown(step)
                if self.new_param_warmup is not None:
                    self.new_param_warmup.apply(step)
                if self.progressive_scheduler is not None:
                    self.progressive_scheduler.apply(step)
                try:
                    loss_val, batch_out, probe_res, attn = self.step_runner.run_step(
                        step, lambda: self._next_batch(loader_state),
                        lambda: self.train_loader.last_wait_seconds, step == start_step + 1,
                    )
                except StopIteration:
                    logger.info(
                        f"Streaming epoch complete after {step - 1} steps "
                        f"(epochs_done={self._stream_epochs_done})."
                    )
                    break
                if step == start_step + 1 and hasattr(self.model, "detach_port_hooks"):
                    detached = int(self.model.detach_port_hooks())  # type: ignore[operator]
                    if detached > 0:
                        logger.info(
                            "Detached {} PortValidator hooks after step {} contract check.",
                            detached,
                            step,
                        )
                if fp8_diag is not None and fp8_diag.is_active(step):
                    fp8_s = fp8_diag.inspect_step(
                        step, loss_val, batch_out, self.config.grad_clip_norm
                    )
                    if fp8_s:
                        tb.log_scalars(step, fp8_s)
                final_step = step
                steps.append(step)
                losses.append(loss_val)
                last_grads = probe_res.get("param_norms") or last_grads
                last_attn = attn.detach().cpu() if attn is not None else last_attn
                if self.dataset_unique_tokens is not None:
                    batch_out["dataset_unique_tokens"] = self.dataset_unique_tokens
                self.metric_suite.update(batch_out)
                con_s, tb_s = self.metric_suite.collect(step)
                if (
                    self.config.z_loss_coeff > 0.0
                    and "z_loss" in batch_out
                    and (step % 100 == 0 or step == 1 or step == self.total_steps)
                ):
                    tb_s["train/loss/z_loss"] = float(batch_out["z_loss"])
                    con_s["train/loss/z_loss"] = float(batch_out["z_loss"])
                if con_s:
                    console.log_scalars(step, con_s)
                if tb_s:
                    tb.log_scalars(step, tb_s)
                if self.histogram_watcher is not None and self.histogram_watcher.should_log(step):
                    self.histogram_watcher.flush(tb, step)
                if (val_m := self._maybe_validate(step, console, tb)) is not None:
                    val_history.append(val_m)
                    val_steps.append(step)
                    val_losses.append(val_m["val/loss"])
                is_scheduled = step % self.config.save_every_steps == 0 or step == self.total_steps
                if save_requested or is_scheduled:
                    on_demand = save_requested
                    save_requested = False
                    self._save_step_checkpoint(step)
                    last_saved_step = step
                    if not stop_requested:
                        if on_demand:
                            logger.info(
                                f"Saved on-demand checkpoint at step {step}; triggering HF push."
                            )
                            self.hf_syncer.trigger_push()
                        elif self.config.hf_sync.push_on_save:
                            logger.info(
                                f"Saved scheduled checkpoint at step {step}; triggering HF push."
                            )
                            self.hf_syncer.trigger_push()
                    if stop_requested:
                        logger.warning(f"Saved checkpoint at step {step} before graceful shutdown.")
                        break
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
            if final_step > last_saved_step:
                try:
                    logger.info(f"Saving final checkpoint at step {final_step} before exit.")
                    self._save_step_checkpoint(final_step)
                except Exception as exc:
                    logger.warning(f"Final checkpoint save failed at step {final_step}: {exc}")
        self._render_plots(steps, losses, val_steps, val_losses, last_grads, last_attn)
        return {
            "final_step": final_step, "loss_history": losses,
            "val_history": val_history, "ckpt_dir": str(self.output_dir),
        }

    def train(self) -> dict[str, Any]:
        """Run training and return ``{"final_step", "loss_history", "val_history", "ckpt_dir"}``."""
        log_p = Path("configs/logging/default.yaml")
        cfg = LoggingConfig.from_yaml(log_p) if log_p.is_file() else None
        configure_logging(self.output_dir, config=cfg)
        console = ConsoleLogger("train")
        self.metric_suite.start()
        start_step = 0
        latest_local = self.ckpt_manager.latest_path()
        if self.config.resume_from:
            start_step = self._restore(self.config.resume_from)
        elif self.config.auto_resume and latest_local is not None:
            logger.info("Auto-resuming from local checkpoint '{}'.", latest_local)
            start_step = self._restore(latest_local)
        elif self.config.init_from:
            self._init_from_checkpoint(self.config.init_from)
        tb = TensorBoardLogger(
            self.output_dir / "tb",
            purge_step=(start_step if start_step > 0 else None),
            latest_tag=True,
        )
        ModelSummaryLogger.log_startup(self.model, self.config)
        if self._checkpoint_load_summary is not None:
            ModelSummaryLogger.log_checkpoint_match(self._checkpoint_load_summary)
        fp8_diag: Fp8Diagnostics | None = None
        if self.config.torch_titan_fp8.enabled:
            fp8_diag = Fp8Diagnostics(
                self.model, self.config.torch_titan_fp8, self.device,
                start_step=start_step, optimizer=self.optimizer,
            )
            fp8_diag.log_startup_audit()
        RunConfigSnapshotter(
            output_dir=self.output_dir,
            config=self.config,
            model=self.model,
            device=self.device,
            total_steps=self.total_steps,
            domain_names=self.domain_names,
            dataset_unique_tokens=self.dataset_unique_tokens,
            logging_config_path=log_p if log_p.is_file() else None,
        ).write()
        self.hf_syncer.push_configs_async()
        horizon = self.total_steps if self.total_steps is not None else "EOF"
        logger.info(
            f"Starting Helion training from step {start_step} to {horizon} "
            f"(dataset unique tokens={self.dataset_unique_tokens})."
        )
        self.hf_syncer.start()
        try:
            return self._run_loop(start_step, console, tb, fp8_diag=fp8_diag)
        finally:
            self.hf_syncer.stop(final_push=True)
            if self.histogram_watcher is not None:
                self.histogram_watcher.remove_hooks()
            self.metric_suite.close()
            tb.close()
