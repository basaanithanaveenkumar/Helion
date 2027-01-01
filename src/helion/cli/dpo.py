"""CLI entry point ``helion-dpo`` for Direct Preference Optimization post-training."""

import argparse
import copy
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from loguru import logger
from torch import Tensor

from helion.cli.train import _load_model_from_yaml
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.mixing.rl_stream_mixer import RlStreamMixer
from helion.data.preprocessing.dpo_pair_collator import DpoPairCollator
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.log_setup import configure_logging
from helion.rl.config.dpo_config import DpoConfig
from helion.rl.pipelines.dpo_runner import DpoRunner
from helion.training.checkpointing.rng_state import RngState


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``helion-dpo``."""
    parser = argparse.ArgumentParser(
        prog="helion-dpo",
        description="Run Helion DPO preference alignment training.",
    )
    parser.add_argument("--config", required=True, help="Path to DpoConfig YAML file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--resume", default=None, help="Optional DPO checkpoint path to resume.")
    return parser


def _load_model(cfg: DpoConfig, device: torch.device) -> torch.nn.Module:
    if not cfg.model_config_path:
        raise ConfigSchemaError("DpoConfig must specify 'model_config'.")
    model: torch.nn.Module = _load_model_from_yaml(cfg.model_config_path)  # type: ignore[assignment]
    if cfg.init_from:
        raw = torch.load(cfg.init_from, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(state)
    return model.to(device)


def _load_ref_model(
    cfg: DpoConfig, policy_model: torch.nn.Module, device: torch.device
) -> torch.nn.Module | None:
    if cfg.reference_free:
        return None
    if cfg.ref_model_path:
        if not cfg.model_config_path:
            raise ConfigSchemaError("DpoConfig must specify 'model_config' with ref_model_path.")
        ref: torch.nn.Module = _load_model_from_yaml(  # type: ignore[assignment]
            cfg.model_config_path
        )
        raw = torch.load(cfg.ref_model_path, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        ref.load_state_dict(state)
        return ref.to(device).eval()
    return copy.deepcopy(policy_model).to(device).eval()


def _iter_preference_batches(
    mixer: RlStreamMixer, collator: DpoPairCollator, batch_size: int
) -> Iterator[dict[str, Tensor]]:
    buffer: list[dict[str, object]] = []
    for record in mixer:
        buffer.append(record)
        if len(buffer) >= batch_size:
            yield collator.collate(buffer)
            buffer = []


def _run_dpo_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI flags, wire stream mixer + collator + models, and run DPO training."""
    args = _build_parser().parse_args(argv)
    cfg = DpoConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    output_dir = Path(cfg.output_dir)
    configure_logging(output_dir)
    RngState.seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not cfg.tokenizer_path:
        raise ConfigSchemaError("DpoConfig must specify 'tokenizer_path'.")
    tokenizer = HelionTokenizer.load(cfg.tokenizer_path)
    mixer = RlStreamMixer.from_yaml(cfg.data_mix, allow_teacher_tos=cfg.allow_teacher_tos)
    collator = DpoPairCollator(tokenizer=tokenizer, max_seq_len=cfg.max_seq_len)
    model = _load_model(cfg, device)
    ref_model = _load_ref_model(cfg, model, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    runner = DpoRunner(cfg, model, optimizer, ref_model=ref_model, device=device)
    logger.info(
        "Starting DPO: loss_type={} beta={} steps={} -> {}",
        cfg.loss_type, cfg.beta, cfg.max_steps, output_dir,
    )
    runner.train(_iter_preference_batches(mixer, collator, cfg.batch_size), resume_from=args.resume)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-dpo`` with single-site exception handling."""
    return ExceptionHandler.run(lambda: _run_dpo_cli(argv), context="helion-dpo")


if __name__ == "__main__":
    raise SystemExit(main())
