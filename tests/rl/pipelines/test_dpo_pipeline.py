"""Integration tests for DpoConfig, DpoStep, DpoRunner, and helion-dpo CLI parser."""

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from helion.cli.dpo import _build_parser
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.rl.config.dpo_config import DpoConfig
from helion.rl.pipelines.dpo_runner import DpoRunner
from helion.rl.pipelines.dpo_step import DpoStep

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _TinyCausalLM(nn.Module):
    """Minimal CPU causal LM returning either raw logits Tensor or dict['logits']."""

    def __init__(self, vocab_size: int = 32, dim: int = 16, return_dict: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size)
        self.return_dict = return_dict

    def forward(self, input_ids: Tensor) -> Tensor | dict[str, Tensor]:
        logits = self.head(self.embed(input_ids))
        return {"logits": logits} if self.return_dict else logits


def _make_batch(seed: int = 0, batch_size: int = 2, seq_len: int = 6) -> dict[str, Tensor]:
    """Build a deterministic synthetic preference batch on CPU."""
    gen = torch.Generator().manual_seed(seed)
    chosen_ids = torch.randint(1, 31, (batch_size, seq_len), generator=gen, dtype=torch.long)
    rejected_ids = torch.randint(1, 31, (batch_size, seq_len), generator=gen, dtype=torch.long)
    chosen_labels = chosen_ids.clone()
    chosen_labels[:, :2] = -100
    rejected_labels = rejected_ids.clone()
    rejected_labels[:, :2] = -100
    return {
        "chosen_input_ids": chosen_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_ids,
        "rejected_labels": rejected_labels,
    }


def test_dpo_config_validates_repo_yamls_and_rejects_errors(tmp_path: Path) -> None:
    """DpoConfig loads 700M/7B YAMLs and rejects unknown fields, bad loss_type, and bad YAML."""
    cfg_700m = DpoConfig.from_yaml(_REPO_ROOT / "configs/training/dpo/helion_700m_dpo.yaml")
    cfg_7b = DpoConfig.from_yaml(_REPO_ROOT / "configs/training/dpo/helion_7b_dpo.yaml")
    assert cfg_700m.beta > 0.0
    assert cfg_7b.beta > 0.0

    with pytest.raises(FileNotFoundError):
        DpoConfig.from_yaml(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("beta: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        DpoConfig.from_yaml(bad_yaml)

    unknown_yaml = tmp_path / "unknown.yaml"
    unknown_yaml.write_text("beta: 0.1\nunknown_field: 123\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        DpoConfig.from_yaml(unknown_yaml)

    bad_loss_yaml = tmp_path / "bad_loss.yaml"
    bad_loss_yaml.write_text("loss_type: invalid_variant\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        DpoConfig.from_yaml(bad_loss_yaml)


@pytest.mark.parametrize("return_dict", [False, True])
def test_dpo_step_live_frozen_ref_model_updates_policy_only(return_dict: bool) -> None:
    """Live ref_model mode updates policy weights while keeping ref_model frozen and unchanged."""
    torch.manual_seed(7)
    policy = _TinyCausalLM(return_dict=return_dict)
    ref_model = copy.deepcopy(policy)
    ref_before = {k: v.clone() for k, v in ref_model.state_dict().items()}
    policy_before = {k: v.clone() for k, v in policy.state_dict().items()}

    cfg = DpoConfig(beta=0.1, lr=1e-2, grad_accum_steps=1, max_steps=1)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    step = DpoStep(cfg, policy, optimizer, ref_model=ref_model, device=torch.device("cpu"))

    for param in ref_model.parameters():
        assert not param.requires_grad

    metrics = step.run_step([_make_batch(seed=1)])
    assert "loss" in metrics and "reward_margin" in metrics

    assert any(not torch.equal(policy.state_dict()[k], policy_before[k]) for k in policy_before)
    for k, v in ref_before.items():
        assert torch.equal(ref_model.state_dict()[k], v)


def test_dpo_step_precomputed_ref_reference_free_and_missing_ref_error() -> None:
    """Precomputed ref logps and reference_free work without ref_model; missing ref raises."""
    torch.manual_seed(11)
    policy = _TinyCausalLM()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)

    # Precomputed ref logps without ref_model
    batch = _make_batch(seed=2)
    batch["ref_chosen_logps"] = torch.tensor([-5.0, -4.5])
    batch["ref_rejected_logps"] = torch.tensor([-5.5, -4.8])
    step_pre = DpoStep(DpoConfig(reference_free=False), policy, optimizer, ref_model=None)
    out_pre = step_pre.run_step([batch])
    assert torch.isfinite(torch.tensor(out_pre["loss"]))

    # Reference-free without ref_model
    step_rf = DpoStep(DpoConfig(reference_free=True), policy, optimizer, ref_model=None)
    out_rf = step_rf.run_step([_make_batch(seed=3)])
    assert torch.isfinite(torch.tensor(out_rf["loss"]))

    # Missing both ref_model and precomputed ref logps raises ValueError
    step_missing = DpoStep(DpoConfig(reference_free=False), policy, optimizer, ref_model=None)
    with pytest.raises(ValueError, match="ref_model"):
        step_missing.run_step([_make_batch(seed=4)])


def test_dpo_step_gradient_accumulation_two_microbatches() -> None:
    """Gradient accumulation across 2 microbatches averages loss and updates weights."""
    torch.manual_seed(19)
    policy = _TinyCausalLM()
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    cfg = DpoConfig(reference_free=True, grad_accum_steps=2, lr=1e-2)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    step = DpoStep(cfg, policy, optimizer)

    metrics = step.run_step([_make_batch(seed=10), _make_batch(seed=11)])
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert any(not torch.equal(policy.state_dict()[k], before[k]) for k in before)


def test_dpo_runner_train_logs_checkpoints_and_resumes(tmp_path: Path) -> None:
    """DpoRunner writes train.log, TensorBoard events, checkpoints, and resumes cleanly."""
    torch.manual_seed(23)
    out_dir = tmp_path / "dpo_run"
    cfg = DpoConfig(
        output_dir=str(out_dir),
        reference_free=True,
        grad_accum_steps=1,
        max_steps=2,
        log_every_steps=1,
        save_every_steps=2,
        lr=1e-2,
    )
    model = _TinyCausalLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    runner = DpoRunner(cfg, model, optimizer, device=torch.device("cpu"))

    batches = [_make_batch(seed=30), _make_batch(seed=31)]
    last_metrics = runner.train(batches)

    assert runner.global_step == 2
    assert "dpo/loss" in last_metrics
    assert (out_dir / "train.log").is_file()
    assert (out_dir / "tb").is_dir()
    assert (out_dir / "step_000002.pt").is_file()
    assert (out_dir / "latest.pt").is_file()

    # Resume into fresh model/optimizer and verify global_step == 2 and identical weights
    fresh_model = _TinyCausalLM()
    fresh_opt = torch.optim.AdamW(fresh_model.parameters(), lr=cfg.lr)
    resumed = DpoRunner(cfg, fresh_model, fresh_opt, device=torch.device("cpu"))
    loaded_step = resumed.load_checkpoint(out_dir / "latest.pt")

    assert loaded_step == 2
    assert resumed.global_step == 2
    for key, tensor in model.state_dict().items():
        assert torch.equal(fresh_model.state_dict()[key], tensor)


def test_dpo_cli_parser() -> None:
    """helion.cli.dpo._build_parser parses --config, --max-steps, and --resume."""
    args = _build_parser().parse_args(
        ["--config", "dpo.yaml", "--max-steps", "5", "--resume", "latest.pt"]
    )
    assert args.config == "dpo.yaml"
    assert args.max_steps == 5
    assert args.resume == "latest.pt"
