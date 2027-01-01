"""Integration and unit tests for PPO config, ``PpoStep``, ``PpoRunner``, and CLI parser."""

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from helion.cli.ppo import _build_parser
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.nn.blocks.heads.value_head import ValueHead
from helion.rl.config.ppo_config import PpoConfig
from helion.rl.pipelines.ppo_runner import PpoRunner
from helion.rl.pipelines.ppo_step import PpoStep
from helion.rl.policies.rollout_sampler import RolloutSampler

REPO_ROOT = Path(__file__).resolve().parents[3]


class _TinyActorCriticLm(nn.Module):
    """Minimal CPU causal LM returning both ``logits`` and ``hidden_states``."""

    def __init__(self, vocab_size: int = 16, model_dim: int = 12) -> None:
        super().__init__()
        self.model_dim = model_dim
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.proj = nn.Linear(model_dim, model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        hidden = torch.tanh(self.proj(self.embed(input_ids)))
        return {"logits": self.lm_head(hidden), "hidden_states": hidden}


class _RawLogitsLm(nn.Module):
    """Minimal CPU causal LM returning raw logits ``Tensor`` only."""

    def __init__(self, vocab_size: int = 16, model_dim: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.lm_head = nn.Linear(model_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.lm_head(self.embed(input_ids))


def test_ppo_config_loads_shipped_yamls_and_rejects_invalid(tmp_path: Path) -> None:
    """Verify ``PpoConfig.from_yaml`` loads 700M/7B configs and rejects invalid inputs."""
    cfg_700m = PpoConfig.from_yaml(REPO_ROOT / "configs/training/ppo/helion_700m_ppo.yaml")
    cfg_7b = PpoConfig.from_yaml(REPO_ROOT / "configs/training/ppo/helion_7b_ppo.yaml")
    assert cfg_700m.ppo_epochs >= 1
    assert cfg_7b.ppo_epochs >= 1

    with pytest.raises(FileNotFoundError):
        PpoConfig.from_yaml(tmp_path / "missing.yaml")

    unknown_yaml = tmp_path / "unknown.yaml"
    unknown_yaml.write_text("clip_eps: 0.2\nunknown_field: 123\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        PpoConfig.from_yaml(unknown_yaml)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("clip_eps: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        PpoConfig.from_yaml(bad_yaml)


def test_ppo_step_updates_actor_critic_keeps_ref_frozen_and_supports_hidden_fn() -> None:
    """Verify ``PpoStep`` updates policy + critic, freezes ``ref_model``, and handles ``hidden_fn``."""  # noqa: E501
    torch.manual_seed(123)
    cfg = PpoConfig(ppo_epochs=2, lr=1e-2, kl_coeff=0.05)
    model = _TinyActorCriticLm(vocab_size=16, model_dim=12)
    ref_model = copy.deepcopy(model)
    value_head = ValueHead(model_dim=12)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(value_head.parameters()), lr=cfg.lr
    )
    step = PpoStep(config=cfg, model=model, value_head=value_head, optimizer=optimizer, ref_model=ref_model)  # noqa: E501

    assert all(not p.requires_grad for p in ref_model.parameters())
    ref_before = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    model_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    vh_before = {k: v.detach().clone() for k, v in value_head.state_dict().items()}

    sequences = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]], dtype=torch.long)
    response_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]])
    with torch.no_grad():
        old_log_probs = RolloutSampler.sequence_log_probs(
            model(sequences)["logits"], sequences, response_mask
        )
    token_rewards = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]])

    metrics = step.run_step(sequences, response_mask, old_log_probs, token_rewards)
    assert "loss" in metrics and "policy_loss" in metrics and "value_loss" in metrics

    for k, v in ref_model.state_dict().items():
        torch.testing.assert_close(v, ref_before[k])
    assert any(not torch.equal(v, model_before[k]) for k, v in model.state_dict().items())
    assert any(not torch.equal(v, vh_before[k]) for k, v in value_head.state_dict().items())

    # Raw-logits model without hidden_fn must raise ValueError; with hidden_fn must succeed.
    raw_model = _RawLogitsLm(vocab_size=16, model_dim=12)
    raw_vh = ValueHead(model_dim=12)
    raw_opt = torch.optim.AdamW(list(raw_model.parameters()) + list(raw_vh.parameters()), lr=1e-2)
    step_no_hidden = PpoStep(config=cfg, model=raw_model, value_head=raw_vh, optimizer=raw_opt)
    with pytest.raises(ValueError, match="hidden_states"):
        step_no_hidden.run_step(sequences, response_mask, old_log_probs, token_rewards)

    step_with_hidden = PpoStep(
        config=cfg,
        model=raw_model,
        value_head=raw_vh,
        optimizer=raw_opt,
        hidden_fn=lambda seqs: raw_model.embed(seqs),
    )
    out = step_with_hidden.run_step(sequences, response_mask, old_log_probs, token_rewards)
    assert "loss" in out


def test_ppo_runner_end_to_end_and_clean_resume(tmp_path: Path) -> None:
    """Verify ``PpoRunner`` runs 2 online steps, writes logs/ckpts, and resumes cleanly."""
    torch.manual_seed(42)
    out_dir = tmp_path / "ppo_run"
    cfg = PpoConfig(
        output_dir=str(out_dir),
        max_steps=2,
        ppo_epochs=1,
        max_new_tokens=3,
        log_every_steps=1,
        save_every_steps=2,
        lr=1e-2,
    )
    model = _TinyActorCriticLm(vocab_size=16, model_dim=12)
    ref_model = copy.deepcopy(model)
    value_head = ValueHead(model_dim=12)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(value_head.parameters()), lr=cfg.lr
    )

    def _reward_fn(sequences: Tensor, prompt_len: int, targets: list[str]) -> Tensor:
        _ = prompt_len, targets
        return torch.ones(sequences.shape[0], dtype=torch.float32)

    runner = PpoRunner(
        config=cfg,
        model=model,
        value_head=value_head,
        optimizer=optimizer,
        reward_fn=_reward_fn,
        ref_model=ref_model,
    )
    batches = [{"prompt_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.long), "targets": ["a", "b"]}]  # noqa: E501
    runner.train(batches)

    assert runner.global_step == 2
    assert (out_dir / "train.log").is_file()
    assert (out_dir / "tb").is_dir()
    assert (out_dir / "step_000002.pt").is_file()
    assert (out_dir / "latest.pt").is_file()

    # Resume into a fresh runner and verify global_step == 2 and identical state dicts.
    fresh_model = _TinyActorCriticLm(vocab_size=16, model_dim=12)
    fresh_vh = ValueHead(model_dim=12)
    fresh_opt = torch.optim.AdamW(
        list(fresh_model.parameters()) + list(fresh_vh.parameters()), lr=cfg.lr
    )
    resumed_runner = PpoRunner(
        config=cfg,
        model=fresh_model,
        value_head=fresh_vh,
        optimizer=fresh_opt,
        reward_fn=_reward_fn,
    )
    resumed_runner.train(batches, resume_from=out_dir / "latest.pt")

    assert resumed_runner.global_step == 2
    for k, v in model.state_dict().items():
        torch.testing.assert_close(fresh_model.state_dict()[k], v)
    for k, v in value_head.state_dict().items():
        torch.testing.assert_close(fresh_vh.state_dict()[k], v)


def test_ppo_cli_parser_args() -> None:
    """Verify ``helion.cli.ppo._build_parser`` parses ``--config``, ``--max-steps``, ``--resume``."""  # noqa: E501
    args = _build_parser().parse_args(
        ["--config", "cfg.yaml", "--max-steps", "5", "--resume", "latest.pt"]
    )
    assert args.config == "cfg.yaml"
    assert args.max_steps == 5
    assert args.resume == "latest.pt"
