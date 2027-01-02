"""Integration and unit tests for GRPO config, ``GrpoRunner``, and CLI parser."""

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError
from torch import Tensor

from helion.cli.grpo import _build_parser
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.rl.config.grpo_config import GrpoConfig
from helion.rl.pipelines.grpo_runner import GrpoRunner

REPO_ROOT = Path(__file__).resolve().parents[3]


class _TinyCausalLm(nn.Module):
    """Minimal CPU causal LM returning ``{'logits': ...}``."""

    def __init__(self, vocab_size: int = 16, model_dim: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        return {"logits": self.lm_head(self.embed(input_ids))}


def test_grpo_config_loads_shipped_yamls_and_rejects_invalid(tmp_path: Path) -> None:
    """Verify ``GrpoConfig.from_yaml`` loads 700M/7B configs and rejects invalid inputs."""
    cfg_700m = GrpoConfig.from_yaml(REPO_ROOT / "configs/training/grpo/helion_700m_grpo.yaml")
    cfg_7b = GrpoConfig.from_yaml(REPO_ROOT / "configs/training/grpo/helion_7b_grpo.yaml")
    assert cfg_700m.group_size >= 2
    assert cfg_7b.group_size >= 2

    with pytest.raises(FileNotFoundError):
        GrpoConfig.from_yaml(tmp_path / "missing.yaml")

    unknown_yaml = tmp_path / "unknown.yaml"
    unknown_yaml.write_text("group_size: 4\nunknown_field: true\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        GrpoConfig.from_yaml(unknown_yaml)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("group_size: [broken\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        GrpoConfig.from_yaml(bad_yaml)


def test_grpo_runner_end_to_end_and_clean_resume(tmp_path: Path) -> None:
    """Verify ``GrpoRunner`` runs 2 online steps with frozen ref, updates policy, and resumes."""
    torch.manual_seed(42)
    out_dir = tmp_path / "grpo_run"
    cfg = GrpoConfig(
        output_dir=str(out_dir),
        group_size=3,
        max_steps=2,
        max_new_tokens=3,
        kl_coeff=0.05,
        curriculum_enabled=False,
        log_every_steps=1,
        save_every_steps=2,
        lr=1e-2,
    )
    model = _TinyCausalLm(vocab_size=16, model_dim=12)
    ref_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def _reward_fn(sequences: Tensor, prompt_len: int, target: str) -> Tensor:
        _ = prompt_len, target
        # Return non-constant group rewards (G,) so GRPO advantages are non-zero.
        return torch.linspace(0.0, 1.0, steps=sequences.shape[0], dtype=torch.float32)

    runner = GrpoRunner(
        config=cfg,
        model=model,
        optimizer=optimizer,
        reward_fn=_reward_fn,
        ref_model=ref_model,
    )
    assert all(not p.requires_grad for p in ref_model.parameters())
    ref_before = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    model_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    prompt_items = [
        {"prompt_id": "p0", "prompt_ids": torch.tensor([[1, 2, 3]], dtype=torch.long), "target": "1"}  # noqa: E501
    ]
    runner.train(prompt_items)

    assert runner.global_step == 2
    for k, v in ref_model.state_dict().items():
        torch.testing.assert_close(v, ref_before[k])
    assert any(not torch.equal(v, model_before[k]) for k, v in model.state_dict().items())
    assert (out_dir / "train.log").is_file()
    assert (out_dir / "tb").is_dir()
    assert (out_dir / "step_000002.pt").is_file()
    assert (out_dir / "latest.pt").is_file()

    # Resume into a fresh runner and verify global_step == 2 and identical policy weights.
    fresh_model = _TinyCausalLm(vocab_size=16, model_dim=12)
    fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=cfg.lr)
    resumed_runner = GrpoRunner(
        config=cfg,
        model=fresh_model,
        optimizer=fresh_opt,
        reward_fn=_reward_fn,
    )
    resumed_runner.train(prompt_items, resume_from=out_dir / "latest.pt")

    assert resumed_runner.global_step == 2
    for k, v in model.state_dict().items():
        torch.testing.assert_close(fresh_model.state_dict()[k], v)


def test_grpo_config_precision_and_memory_fields() -> None:
    """Verify ``GrpoConfig`` precision, 8-bit optimizer, and checkpointing defaults/validation."""
    default_cfg = GrpoConfig()
    assert default_cfg.precision == "fp32"
    assert default_cfg.use_8bit_optimizer is False
    assert default_cfg.use_gradient_checkpointing is False
    assert default_cfg.checkpoint_every_n_layers == 1

    bf16_cfg = GrpoConfig(
        precision="bf16",
        use_8bit_optimizer=True,
        use_gradient_checkpointing=True,
        checkpoint_every_n_layers=4,
    )
    assert bf16_cfg.precision == "bf16"
    assert bf16_cfg.use_8bit_optimizer is True
    assert bf16_cfg.use_gradient_checkpointing is True
    assert bf16_cfg.checkpoint_every_n_layers == 4

    with pytest.raises(ValidationError):
        GrpoConfig(precision="fp8")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        GrpoConfig(checkpoint_every_n_layers=0)


def test_grpo_runner_bf16_cpu_fallback_produces_finite_metrics(tmp_path: Path) -> None:
    """Verify ``GrpoRunner`` with ``precision='bf16'`` runs on CPU with finite metrics."""
    torch.manual_seed(7)
    out_dir = tmp_path / "grpo_bf16_cpu"
    cfg = GrpoConfig(
        output_dir=str(out_dir),
        precision="bf16",
        group_size=2,
        max_steps=1,
        max_new_tokens=3,
        kl_coeff=0.05,
        curriculum_enabled=False,
        log_every_steps=1,
        save_every_steps=10,
        lr=1e-2,
    )
    model = _TinyCausalLm(vocab_size=16, model_dim=12)
    ref_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    def _reward_fn(sequences: Tensor, prompt_len: int, target: str) -> Tensor:
        _ = prompt_len, target
        return torch.linspace(0.0, 1.0, steps=sequences.shape[0], dtype=torch.float32)

    runner = GrpoRunner(
        config=cfg,
        model=model,
        optimizer=optimizer,
        reward_fn=_reward_fn,
        ref_model=ref_model,
    )
    prompt_items = [
        {"prompt_id": "p0", "prompt_ids": torch.tensor([[1, 2, 3]], dtype=torch.long), "target": "1"}  # noqa: E501
    ]
    result = runner.train(prompt_items)

    assert runner.global_step == 1
    assert (out_dir / "train.log").is_file()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if isinstance(result, dict):
        for key in ("grpo/loss", "grpo/kl", "grpo/mean_reward"):
            assert key in result
            assert math.isfinite(float(result[key]))


def test_grpo_cli_parser_args() -> None:
    """Verify ``helion.cli.grpo._build_parser`` parses ``--config``, ``--max-steps``, ``--resume``."""  # noqa: E501
    args = _build_parser().parse_args(
        ["--config", "cfg.yaml", "--max-steps", "4", "--resume", "latest.pt"]
    )
    assert args.config == "cfg.yaml"
    assert args.max_steps == 4
    assert args.resume == "latest.pt"
