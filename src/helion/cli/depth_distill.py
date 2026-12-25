"""CLI entry point ``helion-depth-distill`` for depth distillation runs."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from helion.cli.train import _load_model_from_yaml
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.log_setup import configure_logging
from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.training.checkpointing.rng_state import RngState
from helion.training.engine.depth_distill_config import DepthDistillConfig
from helion.training.engine.depth_distill_runner import DepthDistillRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helion-depth-distill",
        description="Run Helion depth distillation training.",
    )
    parser.add_argument("--config", required=True, help="Path to DepthDistillConfig YAML file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    return parser


def _next_batch(loader: PretrainLoader, state: dict[str, Any]) -> dict[str, torch.Tensor]:
    while True:
        if state["iter"] is None:
            state["iter"] = iter(loader)
        try:
            return next(state["iter"])
        except StopIteration:
            loader.set_epoch(loader.state_dict()["epoch"] + 1)
            state["iter"] = iter(loader)


def _format_metrics(step: int, metrics: dict[str, float]) -> str:
    items = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
    return f"step={step} {items}"


def _load_model(cfg: DepthDistillConfig, device: torch.device) -> torch.nn.Module:
    if not cfg.model_config_path:
        raise ConfigSchemaError("DepthDistillConfig must specify 'model_config'.")
    model: torch.nn.Module = _load_model_from_yaml(cfg.model_config_path)  # type: ignore[assignment]
    if cfg.init_from:
        raw = torch.load(cfg.init_from, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(state)
    return model.to(device)


def _run_depth_distill_cli(argv: Sequence[str] | None = None) -> int:
    """Parse ``--config`` and ``--max-steps`` and execute depth distillation loop."""
    args = _build_parser().parse_args(argv)
    cfg = DepthDistillConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    output_dir = Path(cfg.output_dir)
    configure_logging(output_dir)
    RngState.seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(cfg, device)
    train_ds = PackedTokenDataset(cfg.train_cache_dir)
    loader = PretrainLoader(train_ds, batch_size=cfg.batch_size, seed=cfg.seed, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    runner = DepthDistillRunner(cfg, model, optimizer, device)
    tb = TensorBoardLogger(output_dir / "tb")
    loader_state: dict[str, Any] = {"iter": None}
    logger.info(
        f"Starting depth distillation: steps={cfg.max_steps} "
        f"student_loops={cfg.student_loops} teacher_loops={cfg.teacher_loops} -> {output_dir}"
    )
    try:
        for step in range(1, cfg.max_steps + 1):
            batches = [_next_batch(loader, loader_state) for _ in range(cfg.grad_accum_steps)]
            metrics = runner.run_step(batches)
            if step == 1 or step % cfg.log_every_steps == 0 or step == cfg.max_steps:
                logger.info(_format_metrics(step, metrics))
                tb.log_scalars(step, metrics)
    finally:
        tb.close()
    logger.info(f"Depth distillation completed at step {cfg.max_steps} -> {output_dir}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-depth-distill`` with single-site error handling."""
    return ExceptionHandler.run(
        lambda: _run_depth_distill_cli(argv), context="helion-depth-distill"
    )


if __name__ == "__main__":
    raise SystemExit(main())
