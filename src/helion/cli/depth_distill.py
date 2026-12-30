"""CLI entry point ``helion-depth-distill`` for depth distillation runs."""

import argparse
from collections.abc import Sequence

from helion.cli.train import _load_model_from_yaml
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.training.engine.depth_distill_config import DepthDistillConfig
from helion.training.engine.depth_distill_trainer import DepthDistillTrainer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helion-depth-distill",
        description="Run Helion depth distillation training.",
    )
    parser.add_argument("--config", required=True, help="Path to DepthDistillConfig YAML file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--init-from", default=None, help="Optional checkpoint to initialize from.")
    return parser


def _run_depth_distill_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, construct ``DepthDistillTrainer``, and run distillation."""
    args = _build_parser().parse_args(argv)
    cfg = DepthDistillConfig.from_yaml(args.config)
    overrides: dict[str, object] = {}
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.resume is not None:
        overrides["resume_from"] = args.resume
        if args.init_from is None:
            # Explicit --resume supersedes any init_from configured in YAML.
            overrides["init_from"] = None
    if args.init_from is not None:
        overrides["init_from"] = args.init_from
    if overrides:
        cfg = cfg.model_copy(update=overrides)
        cfg = DepthDistillConfig.model_validate(cfg.model_dump(by_alias=True))
    if not cfg.model_config_path:
        raise ConfigSchemaError("DepthDistillConfig must specify 'model_config'.")
    model = _load_model_from_yaml(cfg.model_config_path)
    train_ds = PackedTokenDataset(cfg.train_cache_dir)
    loader = PretrainLoader(train_ds, batch_size=cfg.batch_size, seed=cfg.seed, shuffle=True)
    DepthDistillTrainer(cfg, model, loader).train()  # type: ignore[arg-type]
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-depth-distill`` with single-site error handling."""
    return ExceptionHandler.run(
        lambda: _run_depth_distill_cli(argv), context="helion-depth-distill"
    )


if __name__ == "__main__":
    raise SystemExit(main())
