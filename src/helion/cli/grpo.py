"""CLI entry point ``helion-grpo`` for pure-PyTorch online GRPO/RLVR post-training."""

import argparse
import copy
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import Tensor

from helion.cli.train import _load_model_from_yaml
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.mixing.rl_stream_mixer import RlStreamMixer
from helion.data.templates.chat_template import ChatTemplate
from helion.data.templates.chat_template_registry import ChatTemplateRegistry
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.log_setup import configure_logging
from helion.rl.config.grpo_config import GrpoConfig
from helion.rl.pipelines.grpo_runner import GrpoRunner
from helion.rl.policies.rollout_sampler import RolloutSampler
from helion.rl.rewards.exact_match_reward import ExactMatchReward
from helion.training.checkpointing.rng_state import RngState
from helion.training.optimizers.adamw_8bit import AdamW8Bit


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``helion-grpo``."""
    parser = argparse.ArgumentParser(
        prog="helion-grpo", description="Run Helion GRPO/RLVR post-training."
    )
    parser.add_argument("--config", required=True, help="Path to GrpoConfig YAML file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--resume", default=None, help="Optional GRPO checkpoint path to resume.")
    return parser


def _load_model(cfg: GrpoConfig, device: torch.device) -> torch.nn.Module:
    if not cfg.model_config_path:
        raise ConfigSchemaError("GrpoConfig must specify 'model_config'.")
    model: torch.nn.Module = _load_model_from_yaml(cfg.model_config_path)  # type: ignore[assignment]
    if cfg.init_from:
        raw = torch.load(cfg.init_from, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(state)
    if cfg.precision == "bf16" and device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device)
    if cfg.use_gradient_checkpointing:
        if hasattr(model, "set_gradient_checkpointing"):
            model.set_gradient_checkpointing(True, cfg.checkpoint_every_n_layers)  # type: ignore[operator]
        else:
            for mod in model.modules():
                if hasattr(mod, "use_gradient_checkpointing"):
                    mod.use_gradient_checkpointing = True  # type: ignore[assignment]
    return model


def _load_ref_model(
    cfg: GrpoConfig, policy_model: torch.nn.Module, device: torch.device
) -> torch.nn.Module | None:
    if cfg.kl_coeff <= 0.0:
        return None
    if cfg.ref_model_path:
        if not cfg.model_config_path:
            raise ConfigSchemaError("GrpoConfig must specify 'model_config' with ref_model_path.")
        ref: torch.nn.Module = _load_model_from_yaml(  # type: ignore[assignment]
            cfg.model_config_path
        )
        raw = torch.load(cfg.ref_model_path, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        ref.load_state_dict(state)
    else:
        ref = copy.deepcopy(policy_model)
    if cfg.precision == "bf16" and device.type == "cuda":
        return ref.to(device=device, dtype=torch.bfloat16).eval()
    return ref.to(device).eval()


def _iter_prompt_items(
    mixer: RlStreamMixer,
    tokenizer: HelionTokenizer,
    template: ChatTemplate,
    enable_thinking: bool | None = None,
) -> Iterator[dict[str, Any]]:
    for idx, record in enumerate(mixer):
        messages = record.get("messages")
        if isinstance(messages, list) and messages:
            token_ids = template.encode_prompt(
                tokenizer, messages, enable_thinking=enable_thinking
            )
        else:
            token_ids = tokenizer.encode(str(record["prompt"]), allow_special=True)
        yield {
            "prompt_id": f"{record.get('domain', 'rlvr')}_{idx}",
            "prompt_ids": torch.tensor([token_ids], dtype=torch.long),
            "target": str(record.get("verifier_target", "")),
        }


def _run_grpo_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, wire rollout sampler + verifier + policy, and run GRPO."""
    args = _build_parser().parse_args(argv)
    cfg = GrpoConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    output_dir = Path(cfg.output_dir)
    configure_logging(output_dir)
    RngState.seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not cfg.tokenizer_path:
        raise ConfigSchemaError("GrpoConfig must specify 'tokenizer_path'.")
    tokenizer = HelionTokenizer.load(cfg.tokenizer_path)
    mixer = RlStreamMixer.from_yaml(cfg.data_mix, allow_teacher_tos=cfg.allow_teacher_tos)
    model = _load_model(cfg, device)
    ref_model = _load_ref_model(cfg, model, device)
    if cfg.use_8bit_optimizer:
        optimizer: torch.optim.Optimizer = AdamW8Bit(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            use_kahan=(cfg.precision == "bf16"),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
    rewarder = ExactMatchReward()

    def _reward_fn(sequences: Tensor, prompt_len: int, target: str) -> Tensor:
        preds = [tokenizer.decode(row[prompt_len:].tolist(), skip_special_tokens=True) for row in sequences]  # noqa: E501
        refs = [target] * len(preds)
        return torch.tensor(rewarder.score_batch(preds, refs), dtype=torch.float32, device=sequences.device)  # noqa: E501

    template = ChatTemplateRegistry.get_default().get(cfg.chat_template)
    stop_ids = template.stop_token_ids(tokenizer)
    if tokenizer.special_tokens.eos_id not in stop_ids:
        stop_ids = (*stop_ids, tokenizer.special_tokens.eos_id)
    sampler = RolloutSampler(
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        stop_token_ids=stop_ids,
        pad_token_id=tokenizer.special_tokens.pad_id,
    )
    runner = GrpoRunner(
        cfg, model, optimizer, _reward_fn, sampler=sampler, ref_model=ref_model, device=device
    )
    logger.info(
        "Starting GRPO: template={} G={} steps={} -> {}",
        template.name, cfg.group_size, cfg.max_steps, output_dir,
    )
    runner.train(
        _iter_prompt_items(mixer, tokenizer, template, enable_thinking=cfg.enable_thinking),
        resume_from=args.resume,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-grpo`` with single-site exception handling."""
    return ExceptionHandler.run(lambda: _run_grpo_cli(argv), context="helion-grpo")


if __name__ == "__main__":
    raise SystemExit(main())
