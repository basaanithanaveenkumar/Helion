"""CLI entry point ``helion-train`` for launching and resuming pretraining runs."""

import argparse
import threading
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml
from loguru import logger

import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
import helion.nn.models.llm  # noqa: F401
from helion.cli.pretrain_preparer import PretrainPreparer
from helion.core.builder import _StrictSafeLoader, build_from_config
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.core.registry import MODELS
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.data.loaders.rolling_batch_loader import RollingBatchLoader
from helion.data.packing.full_dataset_streamer import FullDatasetStreamer
from helion.data.packing.rolling_producer import RollingProducer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.metric_suite import MetricSuite
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helion-train", description="Run Helion LLM pretraining.")
    parser.add_argument("--config", required=True, help="Path to TrainConfig YAML file.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    return parser


def _load_model_from_yaml(path: str | Path) -> object:
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Model config not found: {yaml_path}")
    data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    if not isinstance(data, dict):
        raise ConfigSchemaError(f"Model config {yaml_path} must be a YAML mapping.")
    if SequentialModelExpander.is_sequential_model(data):
        block_defs = RecipeRunner().load_block_defs()
        model_name, expanded, merged = SequentialModelExpander().expand(data, block_defs)
        return GraphModule(expanded, level="model", node_path=model_name, block_defs=merged)
    if "nodes" in data:
        block_defs = RecipeRunner().load_block_defs()
        return GraphModule(data, level="model", node_path=yaml_path.stem, block_defs=block_defs)
    return build_from_config(data, registry=MODELS)


def _load_train_config(path: str | Path) -> TrainConfig:
    yaml_path = Path(path)
    raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    if isinstance(raw, dict) and ("stages" in raw or "base" in raw):
        resolved = RecipeRunner().load_recipe(yaml_path)
        training_dict = resolved.get("training")
        if isinstance(training_dict, dict):
            return TrainConfig(**training_dict)
    return TrainConfig.from_yaml(yaml_path)


def _build_rolling_train_loader(
    cfg: TrainConfig,
) -> tuple[RollingBatchLoader, threading.Event, threading.Thread]:
    """Start a background ``RollingProducer`` and return a paired ``RollingBatchLoader``."""
    tok = HelionTokenizer.load(cfg.tokenizer_path)
    streamer = FullDatasetStreamer(cfg.data_mix_config)
    sources = streamer.build_sources(split="train")
    producer = RollingProducer(
        cache_dir=cfg.train_cache_dir,
        budget_gb=cfg.rolling_budget_gb,
        shard_tokens=cfg.rolling_shard_tokens,
        poll_seconds=cfg.rolling_poll_seconds,
        seed=cfg.seed,
    )
    stop_event = threading.Event()
    eos_id = getattr(tok, "eos_id", None)
    thread = threading.Thread(
        target=producer.produce,
        args=(sources, tok.encode),
        kwargs={"eos_id": eos_id, "stop_event": stop_event},
        daemon=True,
    )
    thread.start()
    rolling_ds = RollingTokenDataset(
        cache_dir=cfg.train_cache_dir,
        seq_len=cfg.seq_len + 1,
        batch_size=cfg.batch_size,
        budget_gb=cfg.rolling_budget_gb,
        poll_seconds=cfg.rolling_poll_seconds,
    )
    loader = RollingBatchLoader(
        rolling_ds,
        prefetch_batches=cfg.rolling_prefetch_batches,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, stop_event, thread


def _run_train_cli(argv: Sequence[str] | None = None) -> int:
    """Parse ``--config``, ``--resume``, ``--max-steps`` and execute ``Trainer.train()``."""
    args = _build_parser().parse_args(argv)
    cfg = _load_train_config(args.config)
    overrides: dict[str, object] = {}
    if args.resume is not None:
        overrides["resume_from"] = args.resume
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
        overrides["num_epochs"] = None
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    if not cfg.model_config_path:
        raise ConfigSchemaError("TrainConfig must specify 'model_config'.")
    model = _load_model_from_yaml(cfg.model_config_path)
    stop_event: threading.Event | None = None
    producer_thread: threading.Thread | None = None
    if cfg.use_rolling_cache:
        logger.info(
            f"Enabling rolling full-dataset cache at '{cfg.train_cache_dir}' "
            f"(budget={cfg.rolling_budget_gb}GB, shard_tokens={cfg.rolling_shard_tokens})."
        )
        train_loader, stop_event, producer_thread = _build_rolling_train_loader(cfg)
    else:
        if cfg.auto_prepare_data:
            PretrainPreparer(
                train_cache_dir=cfg.train_cache_dir,
                val_cache_dir=cfg.val_cache_dir,
                tokenizer_path=cfg.tokenizer_path,
                data_mix_path=cfg.data_mix_config,
                seq_len=cfg.seq_len,
                seed=cfg.seed,
            ).ensure_ready()
        train_ds = PackedTokenDataset(cfg.train_cache_dir)
        train_loader = PretrainLoader(
            train_ds,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    val_loader = None
    if cfg.val_cache_dir and not cfg.use_rolling_cache:
        val_dir = Path(cfg.val_cache_dir)
        if not val_dir.is_dir():
            raise FileNotFoundError(f"Validation cache directory not found: {val_dir}")
        val_ds = PackedTokenDataset(val_dir)
        val_loader = PretrainLoader(
            val_ds, batch_size=cfg.batch_size, seed=cfg.seed, shuffle=False, drop_last=False
        )
    metrics_path = Path(cfg.metrics_config)
    suite = MetricSuite.from_yaml(metrics_path) if metrics_path.is_file() else None
    trainer = Trainer(
        config=cfg,
        model=model,  # type: ignore[arg-type]
        train_loader=train_loader,
        val_loader=val_loader,
        metric_suite=suite,
    )
    try:
        summary = trainer.train()
    finally:
        if stop_event is not None:
            stop_event.set()
        if producer_thread is not None:
            producer_thread.join(timeout=5.0)
    logger.info(f"Training completed at step {summary['final_step']} -> {summary['ckpt_dir']}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-train`` with single-site loguru error handling."""
    return ExceptionHandler.run(lambda: _run_train_cli(argv), context="helion-train")


if __name__ == "__main__":
    raise SystemExit(main())
