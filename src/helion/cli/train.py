"""CLI entry point ``helion-train`` for launching and resuming pretraining runs."""

import argparse
import multiprocessing as mp
import sys
from collections.abc import Sequence
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event as MpEvent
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
from helion.data.packing.mini_dataset_streamer import MiniDatasetStreamer
from helion.data.packing.rolling_producer import RollingProducer
from helion.data.packing.smoke_dataset_streamer import SmokeDatasetStreamer
from helion.data.packing.weighted_dataset_streamer import WeightedDatasetStreamer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.metric_suite import MetricSuite
from helion.training.checkpointing.hf_checkpoint_puller import HfCheckpointPuller
from helion.training.checkpointing.stage_init_loader import StageInitLoader
from helion.training.engine.deepseek_mtp_attacher import DeepSeekMtpAttacher
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer

_DATASET_MODE_MIX: dict[str, str] = {
    "full_pretrain": "configs/data/mixes/pretrain.yaml",
    "mini_pretrain": "configs/data/mixes/pretrain_mini.yaml",
    "smoke_pretrain": "configs/data/mixes/smoke_pretrain.yaml",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helion-train", description="Run Helion LLM pretraining.")
    parser.add_argument("--config", required=True, help="Path to TrainConfig YAML file.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument(
        "--resume-from-hf",
        action="store_true",
        help="Pull latest checkpoint, dataloader_state.json, and tb/ from HF before training.",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Optional checkpoint path for partial weight-only initialization.",
    )
    parser.add_argument(
        "--new-param-warmup-steps",
        type=int,
        default=None,
        help="Steps to train only unmatched params after partial init_from load.",
    )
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


def _run_rolling_producer(
    tokenizer_path: str,
    data_mix_config: str,
    cache_dir: str,
    budget_gb: float,
    shard_tokens: int,
    poll_seconds: float,
    seed: int,
    stop_event: MpEvent,
    seq_len: int | None = None,
) -> None:
    """Entry point for the isolated OS process running ``RollingProducer``."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    tok = HelionTokenizer.load(tokenizer_path)
    mix_raw = yaml.load(Path(data_mix_config).read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    mode = mix_raw.get("mode") if isinstance(mix_raw, dict) else None
    streamer_cls = (
        WeightedDatasetStreamer
        if mode == "weighted"
        else SmokeDatasetStreamer
        if mode == "smoke"
        else MiniDatasetStreamer
        if mode == "mini"
        else FullDatasetStreamer
    )
    streamer = streamer_cls(data_mix_config)
    if seq_len is not None and getattr(streamer, "interleave_unit_tokens", None) == seq_len:
        # Match RollingTokenDataset's (seq_len + 1) window stride so windows stay single-source.
        streamer.interleave_unit_tokens = seq_len + 1  # type: ignore[attr-defined]
    sources = streamer.build_sources(split="train")
    producer = RollingProducer(
        cache_dir=cache_dir,
        budget_gb=budget_gb,
        shard_tokens=shard_tokens,
        poll_seconds=poll_seconds,
        seed=seed,
    )
    eos_id = tok.special_tokens.eos_id
    phase1_done = Path(cache_dir) / "phase1.done"
    if phase1_done.is_file():
        logger.info("Skipping Phase 1 (found '{}'); resuming directly at Phase 2.", phase1_done)
    else:
        producer.produce(
            sources, tok.encode, eos_id=eos_id, stop_event=stop_event,
            encode_batch_fn=tok.encode_batch,
        )
        if not stop_event.is_set():
            phase1_done.write_text("done\n", encoding="utf-8")
    # Chain Phase 2 (cooldown) automatically right after Phase 1 when declared in the mix YAML.
    cooldown_fn = getattr(streamer, "build_cooldown_sources", None)
    if callable(cooldown_fn) and not stop_event.is_set():
        cd_sources = cooldown_fn()
        if cd_sources:
            producer.produce(
                cd_sources, tok.encode, eos_id=eos_id, stop_event=stop_event,
                encode_batch_fn=tok.encode_batch,
            )


def _seed_rolling_cache_from_checkpoint(cfg: TrainConfig) -> bool:
    """Restore embedded ``producer_state`` before spawning producer on an empty cache dir."""
    if not cfg.resume_from:
        return False
    return StageInitLoader.seed_rolling_cache(
        cfg.resume_from, cfg.train_cache_dir, cfg.seq_len, batch_size=cfg.batch_size
    )


def _build_rolling_train_loader(
    cfg: TrainConfig,
) -> tuple[RollingBatchLoader, MpEvent, BaseProcess]:
    """Start an independent ``RollingProducer`` process and paired ``RollingBatchLoader``."""
    rebased_fresh = _seed_rolling_cache_from_checkpoint(cfg)
    if cfg.init_from and cfg.init_restore_loader:
        rebased_fresh = (
            StageInitLoader.seed_rolling_cache(
                cfg.init_from, cfg.train_cache_dir, cfg.seq_len, batch_size=cfg.batch_size
            )
            or rebased_fresh
        )
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    mix_config = (
        _DATASET_MODE_MIX[cfg.dataset_mode]
        if cfg.dataset_mode is not None
        else cfg.data_mix_config
    )
    proc = ctx.Process(
        target=_run_rolling_producer,
        args=(
            cfg.tokenizer_path,
            mix_config,
            cfg.train_cache_dir,
            cfg.rolling_budget_gb,
            cfg.rolling_shard_tokens,
            cfg.rolling_poll_seconds,
            cfg.seed,
            stop_event,
            cfg.seq_len,
        ),
        daemon=True,
    )
    proc.start()
    rolling_ds = RollingTokenDataset(
        cache_dir=cfg.train_cache_dir,
        seq_len=cfg.seq_len + 1,
        batch_size=cfg.batch_size,
        budget_gb=cfg.rolling_budget_gb,
        poll_seconds=cfg.rolling_poll_seconds,
    )
    tok_path = Path(cfg.tokenizer_path)
    if tok_path.is_file():
        token_byte_lengths: list[int] | None = (
            HelionTokenizer.load(tok_path).token_byte_lengths()
        )
    else:
        logger.warning(
            "Tokenizer file '{}' not found; rolling BitsPerByte (num_bytes) disabled.",
            tok_path,
        )
        token_byte_lengths = None
    loader = RollingBatchLoader(
        rolling_ds,
        prefetch_batches=cfg.rolling_prefetch_batches,
        pin_memory=torch.cuda.is_available(),
        token_byte_lengths=token_byte_lengths,
    )
    loader._helion_rebased_fresh_cache = rebased_fresh  # type: ignore[attr-defined]
    return loader, stop_event, proc


def _should_resume_hf_checkpoint(ckpt_path: Path, model: torch.nn.Module) -> bool:
    """Return True when ``ckpt_path`` already contains every key in ``model.state_dict()``."""
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        return False
    state_dict = payload.get("model", payload)
    if not isinstance(state_dict, dict):
        return False
    return set(model.state_dict().keys()).issubset(state_dict.keys())


def _resolve_checkpoint_source(
    cfg: TrainConfig, model: torch.nn.Module | None
) -> TrainConfig:
    """Resolve checkpoint source: explicit > local Stage 2 > remote Stage 2 > Stage 1 HF seed."""
    if cfg.resume_from is not None or cfg.init_from is not None:
        return cfg.model_copy(update={"init_from_hf_path": None})
    if cfg.auto_resume and (local_latest := Path(cfg.output_dir) / "latest.pt").is_file():
        return cfg.model_copy(
            update={"resume_from": str(local_latest), "init_from_hf_path": None}
        )
    if cfg.auto_resume_from_hf:
        pulled = HfCheckpointPuller(cfg.output_dir, cfg.hf_sync).pull_latest()
        if pulled is not None:
            is_full = cfg.new_param_warmup_steps <= 0 or (
                model is not None and _should_resume_hf_checkpoint(pulled, model)
            )
            key = "resume_from" if is_full else "init_from"
            return cfg.model_copy(update={key: str(pulled), "init_from_hf_path": None})
    if cfg.init_from_hf_path:
        pulled_seed = StageInitLoader.pull_hf_init(
            cfg.output_dir, cfg.hf_sync, cfg.init_from_hf_path
        )
        if pulled_seed is None:
            source_path = cfg.init_from_hf_path.strip("/")
            raise FileNotFoundError(
                f"Failed to download Stage 1 init checkpoint "
                f"'{cfg.hf_sync.repo_id}/{source_path}/latest.pt'. "
                "Verify the repository path and that HF_TOKEN is set for private repos, "
                "or pass --init-from / --resume explicitly."
            )
        return cfg.model_copy(update={"init_from": str(pulled_seed), "init_from_hf_path": None})
    return cfg


def _run_train_cli(argv: Sequence[str] | None = None) -> int:
    """Parse ``--config``, ``--resume``, ``--max-steps`` and execute ``Trainer.train()``."""
    args = _build_parser().parse_args(argv)
    cfg = _load_train_config(args.config)
    overrides: dict[str, object] = {}
    if args.resume is not None:
        overrides["resume_from"] = args.resume
        overrides["init_from_hf_path"] = None
    if args.init_from is not None:
        overrides["init_from"] = args.init_from
        overrides["init_from_hf_path"] = None
    if args.new_param_warmup_steps is not None:
        overrides["new_param_warmup_steps"] = args.new_param_warmup_steps
    if args.resume_from_hf:
        overrides["auto_resume_from_hf"] = True
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
        overrides["num_epochs"] = None
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    if not cfg.model_config_path:
        raise ConfigSchemaError("TrainConfig must specify 'model_config'.")
    model = _load_model_from_yaml(cfg.model_config_path)
    assert isinstance(model, torch.nn.Module)
    if cfg.mtp is not None:
        model = DeepSeekMtpAttacher.attach(model, cfg.mtp)
    cfg = _resolve_checkpoint_source(cfg, model)
    stop_event: MpEvent | None = None
    producer_proc: BaseProcess | None = None
    if cfg.use_rolling_cache:
        logger.info(
            f"Enabling rolling full-dataset cache process at '{cfg.train_cache_dir}' "
            f"(budget={cfg.rolling_budget_gb}GB, shard_tokens={cfg.rolling_shard_tokens})."
        )
        train_loader, stop_event, producer_proc = _build_rolling_train_loader(cfg)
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
    if cfg.val_cache_dir:
        val_dir = Path(cfg.val_cache_dir)
        if (val_dir / "manifest.json").is_file():
            val_ds = PackedTokenDataset(val_dir)
            val_loader = PretrainLoader(
                val_ds, batch_size=cfg.batch_size, seed=cfg.seed, shuffle=False, drop_last=False
            )
        elif not cfg.use_rolling_cache:
            raise FileNotFoundError(
                f"Validation cache directory or manifest.json not found: {val_dir}"
            )
        else:
            logger.warning(
                "Validation cache '{}' has no packed manifest.json yet; periodic validation "
                "and best_metrics tracking are disabled until pretrain_val is prepared.",
                val_dir,
            )
    metrics_path = Path(cfg.metrics_config)
    suite = MetricSuite.from_yaml(metrics_path) if metrics_path.is_file() else None
    trainer = Trainer(
        config=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        metric_suite=suite,
    )
    try:
        summary = trainer.train()
    finally:
        if stop_event is not None:
            stop_event.set()
        if producer_proc is not None:
            producer_proc.join(timeout=5.0)
            if producer_proc.is_alive():
                producer_proc.terminate()
                producer_proc.join(timeout=2.0)
    logger.info(f"Training completed at step {summary['final_step']} -> {summary['ckpt_dir']}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-train`` with single-site loguru error handling."""
    return ExceptionHandler.run(lambda: _run_train_cli(argv), context="helion-train")


if __name__ == "__main__":
    raise SystemExit(main())
