"""CLI entry point ``helion-ppo`` for pure-PyTorch online PPO post-training."""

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
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.logging_utils.exception_handler import ExceptionHandler
from helion.logging_utils.log_setup import configure_logging
from helion.nn.blocks.heads.value_head import ValueHead
from helion.rl.config.ppo_config import PpoConfig
from helion.rl.pipelines.ppo_runner import PpoRunner
from helion.rl.policies.rollout_sampler import RolloutSampler
from helion.rl.rewards.exact_match_reward import ExactMatchReward
from helion.training.checkpointing.rng_state import RngState


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``helion-ppo``."""
    parser = argparse.ArgumentParser(prog="helion-ppo", description="Run Helion PPO post-training.")
    parser.add_argument("--config", required=True, help="Path to PpoConfig YAML file.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--resume", default=None, help="Optional PPO checkpoint path to resume.")
    return parser


def _load_model(cfg: PpoConfig, device: torch.device) -> torch.nn.Module:
    if not cfg.model_config_path:
        raise ConfigSchemaError("PpoConfig must specify 'model_config'.")
    model: torch.nn.Module = _load_model_from_yaml(cfg.model_config_path)  # type: ignore[assignment]
    if cfg.init_from:
        raw = torch.load(cfg.init_from, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(state)
    return model.to(device)


def _load_ref_model(
    cfg: PpoConfig, policy_model: torch.nn.Module, device: torch.device
) -> torch.nn.Module | None:
    if cfg.kl_coeff <= 0.0:
        return None
    if cfg.ref_model_path:
        if not cfg.model_config_path:
            raise ConfigSchemaError("PpoConfig must specify 'model_config' with ref_model_path.")
        ref: torch.nn.Module = _load_model_from_yaml(  # type: ignore[assignment]
            cfg.model_config_path
        )
        raw = torch.load(cfg.ref_model_path, map_location=device, weights_only=True)
        state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        ref.load_state_dict(state)
        return ref.to(device).eval()
    return copy.deepcopy(policy_model).to(device).eval()


def _iter_prompts(
    mixer: RlStreamMixer, tokenizer: HelionTokenizer, batch_size: int
) -> Iterator[dict[str, Any]]:
    """Yield left-padded prompt batches so every prompt ends at position ``-1``."""
    pad_id = tokenizer.special_tokens.pad_id
    prompts: list[list[int]] = []
    targets: list[str] = []
    for record in mixer:
        token_ids = tokenizer.encode(str(record["prompt"]), allow_special=True)
        prompts.append(token_ids)
        targets.append(str(record.get("verifier_target", "")))
        if len(prompts) >= batch_size:
            max_len = max(len(ids) for ids in prompts)
            # Left-pad so RolloutSampler reading logits[:, -1, :] sees real prompt tails.
            padded = [[pad_id] * (max_len - len(ids)) + ids for ids in prompts]
            yield {"prompt_ids": torch.tensor(padded, dtype=torch.long), "targets": targets}
            prompts, targets = [], []


def _resolve_model_dim(model: torch.nn.Module) -> int:
    """Resolve hidden size from ``model.model_dim`` or Section 9 ``GraphModule`` metadata."""
    direct = getattr(model, "model_dim", None)
    if isinstance(direct, int) and direct > 0:
        return direct
    nodes_cfg = getattr(model, "nodes_cfg", None)
    if isinstance(nodes_cfg, dict):
        for key in ("lm_head", "final_norm", "embed"):
            cfg = nodes_cfg.get(key)
            if isinstance(cfg, dict) and isinstance(cfg.get("model_dim"), int):
                return int(cfg["model_dim"])
    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if isinstance(weight, Tensor) and weight.ndim == 2:
        return int(weight.shape[-1])
    raise ConfigSchemaError("PPO policy model must expose 'model_dim' or GraphModule lm_head.")


def _build_hidden_fn(model: torch.nn.Module) -> Any:
    """Build a hidden-state extractor using ``GraphModule.forward(return_hidden=True)``."""
    if hasattr(model, "nodes_cfg") and hasattr(model, "exec_order"):
        return lambda seq: model(seq, return_hidden=True)["hidden_states"]
    return None


def _build_ppo_components(
    cfg: PpoConfig, device: torch.device
) -> tuple[HelionTokenizer, RlStreamMixer, torch.nn.Module, ValueHead, torch.nn.Module | None]:
    if not cfg.tokenizer_path:
        raise ConfigSchemaError("PpoConfig must specify 'tokenizer_path'.")
    tokenizer = HelionTokenizer.load(cfg.tokenizer_path)
    mixer = RlStreamMixer.from_yaml(cfg.data_mix, allow_teacher_tos=cfg.allow_teacher_tos)
    model = _load_model(cfg, device)
    value_head = ValueHead(model_dim=_resolve_model_dim(model)).to(device)
    ref_model = _load_ref_model(cfg, model, device)
    return tokenizer, mixer, model, value_head, ref_model


def _run_ppo_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, wire rollout sampler + actor/critic + reward, and run PPO."""
    args = _build_parser().parse_args(argv)
    cfg = PpoConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg = cfg.model_copy(update={"max_steps": args.max_steps})
    output_dir = Path(cfg.output_dir)
    configure_logging(output_dir)
    RngState.seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, mixer, model, value_head, ref_model = _build_ppo_components(cfg, device)
    params = list(model.parameters()) + list(value_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    rewarder = ExactMatchReward()

    def _reward_fn(sequences: Tensor, prompt_len: int, targets: list[str]) -> Tensor:
        preds = [tokenizer.decode(row[prompt_len:].tolist(), skip_special_tokens=True) for row in sequences]  # noqa: E501
        return torch.tensor(rewarder.score_batch(preds, targets), dtype=torch.float32, device=sequences.device)  # noqa: E501

    im_end = tokenizer.special_tokens.id_of("<|im_end|>")
    sampler = RolloutSampler(
        max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature, top_p=cfg.top_p,
        stop_token_ids=(im_end, tokenizer.special_tokens.eos_id),
        pad_token_id=tokenizer.special_tokens.pad_id,
    )
    runner = PpoRunner(
        cfg, model, value_head, optimizer, _reward_fn,
        sampler=sampler, ref_model=ref_model, hidden_fn=_build_hidden_fn(model), device=device,
    )
    logger.info("Starting PPO: steps={} epochs={} -> {}", cfg.max_steps, cfg.ppo_epochs, output_dir)
    runner.train(_iter_prompts(mixer, tokenizer, cfg.batch_size), resume_from=args.resume)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point wrapping ``helion-ppo`` with single-site exception handling."""
    return ExceptionHandler.run(lambda: _run_ppo_cli(argv), context="helion-ppo")


if __name__ == "__main__":
    raise SystemExit(main())
