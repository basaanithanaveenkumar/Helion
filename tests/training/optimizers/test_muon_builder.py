"""Unit and Trainer integration tests for MuonBuilder."""

from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.utils.data import Dataset

from helion.core.registry import OPTIMIZERS
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.logging_utils.metric_suite import MetricSuite
from helion.nn.models.llm.helion_lm import HelionLM
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer
from helion.training.optimizers.muon import Muon
from helion.training.optimizers.muon_builder import MuonBuilder


class _TinyTokenDataset(Dataset[dict[str, Tensor]]):
    """Deterministic in-memory token dataset for fast CPU Trainer tests."""

    def __init__(self, num_rows: int = 4, seq_len: int = 8, vocab_size: int = 32) -> None:
        gen = torch.Generator().manual_seed(3)
        self._tokens = torch.randint(0, vocab_size, (num_rows, seq_len + 1), generator=gen)

    def __len__(self) -> int:
        return int(self._tokens.size(0))

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        row = self._tokens[index]
        return {
            "input_ids": row[:-1],
            "labels": row[1:],
            "num_bytes": torch.tensor(24, dtype=torch.long),
            "domain_id": torch.tensor(0, dtype=torch.long),
        }


def _tiny_helion_lm(use_mtp_head: bool = True, use_bias: bool = True) -> HelionLM:
    return HelionLM(
        vocab_size=32,
        model_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        first_k_dense_layers=1,
        num_routed_experts=2,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
        max_seq_len=16,
        use_mtp_head=use_mtp_head,
        mtp_num_offsets=2,
        use_bias=use_bias,
    )


def test_muon_builder_registered_in_optimizers() -> None:
    """MuonBuilder is registered as 'muon' and instantiable via OPTIMIZERS.build."""
    assert "muon" in OPTIMIZERS
    assert OPTIMIZERS.get("muon") is MuonBuilder
    builder = OPTIMIZERS.build({"type": "muon", "lr": 0.015, "adamw_lr": 5e-4})
    assert isinstance(builder, MuonBuilder)
    assert builder.lr == 0.015
    assert builder.adamw_lr == 5e-4


def test_muon_builder_partitions_hidden_heads_and_1d_params() -> None:
    """Hidden >=2D weights use Muon; embeddings/heads use AdamW decay; 1D uses no-decay."""
    model = _tiny_helion_lm(use_mtp_head=True, use_bias=True)
    builder = MuonBuilder(lr=0.02, adamw_lr=3e-4, weight_decay=0.05)
    opt = builder.build(model)
    assert isinstance(opt, Muon)
    assert len(opt.param_groups) == 3

    muon_group, decay_group, nodecay_group = opt.param_groups
    assert muon_group["use_muon"] is True
    assert muon_group["lr"] == 0.02
    assert muon_group["lr_scale"] == pytest.approx(1.0)
    assert decay_group["use_muon"] is False
    assert decay_group["lr_scale"] == pytest.approx(3e-4 / 0.02)
    assert decay_group["weight_decay"] == 0.05
    assert nodecay_group["use_muon"] is False
    assert nodecay_group["lr_scale"] == pytest.approx(3e-4 / 0.02)
    assert nodecay_group["weight_decay"] == 0.0

    muon_ids = {id(p) for p in muon_group["params"]}
    decay_ids = {id(p) for p in decay_group["params"]}
    nodecay_ids = {id(p) for p in nodecay_group["params"]}

    non_muon_tags = (
        "embed",
        "lm_head",
        "mtp_head",
        "head.",
        "loop_conditioner",
        "entry_modulation",
        "adaptive_delta",
        "elr_modulator",
        "attn_cond",
        "ffn_cond",
        "router",
    )
    for name, param in model.named_parameters():
        low = name.lower()
        if param.ndim < 2:
            assert id(param) in nodecay_ids
        elif any(tag in low for tag in non_muon_tags):
            assert id(param) in decay_ids
        else:
            assert id(param) in muon_ids


def _make_elr_router_routing_module() -> tuple[torch.nn.Module, list[str], list[str]]:
    """Build a tiny module with realistic ELR, router, attention, and expert 2D weights."""
    adamw_names = [
        "loop_conditioner.net.0.weight",
        "entry_modulation.scale.weight",
        "adaptive_delta.exit_gate.weight",
        "adaptive_delta.w_beta.weight",
        "elr_modulator.sublayers.self_attn_1.scale.weight",
        "attn_cond.down.weight",
        "ffn_cond.up.weight",
        "router.gate.weight",
    ]
    muon_names = [
        "self_attn.query_projection.weight",
        "self_attn.output_gate.weight",
        "ffn.gate.weight",
        "routed_experts.0.up.weight",
        "shared_experts.down.weight",
    ]
    root = torch.nn.Module()
    for full_name in adamw_names + muon_names:
        parts = full_name.split(".")
        curr = root
        for part in parts[:-1]:
            if not hasattr(curr, part):
                curr.add_module(part, torch.nn.Module())
            curr = getattr(curr, part)
        curr.register_parameter(parts[-1], torch.nn.Parameter(torch.randn(4, 4)))
    return root, adamw_names, muon_names


def test_muon_builder_routes_elr_and_router_to_adamw() -> None:
    """ELR and MoE router 2D weights route to AdamW decay; attention/FFN/experts use Muon."""
    model, adamw_names, muon_names = _make_elr_router_routing_module()
    opt = MuonBuilder(lr=0.02, adamw_lr=3e-4, weight_decay=0.05).build(model)

    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    adamw_decay_ids = {
        id(p)
        for g in opt.param_groups
        if not g["use_muon"] and g["weight_decay"] > 0.0
        for p in g["params"]
    }
    named = dict(model.named_parameters())
    for name in adamw_names:
        assert id(named[name]) in adamw_decay_ids, name
        assert id(named[name]) not in muon_ids, name
    for name in muon_names:
        assert id(named[name]) in muon_ids, name
        assert id(named[name]) not in adamw_decay_ids, name


def test_muon_builder_validation_and_frozen_model() -> None:
    """MuonBuilder rejects invalid hyperparameters and models with no trainable parameters."""
    with pytest.raises(ValueError):
        MuonBuilder(lr=0.0)
    with pytest.raises(ValueError):
        MuonBuilder(momentum=1.0)
    with pytest.raises(ValueError):
        MuonBuilder(weight_decay=-0.1)

    linear = torch.nn.Linear(4, 4)
    for param in linear.parameters():
        param.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameters"):
        MuonBuilder().build(linear)


def test_trainer_integration_with_muon_optimizer(tmp_path: Path) -> None:
    """Trainer runs end-to-end on CPU with optimizer={'type': 'muon', ...}."""
    model = _tiny_helion_lm(use_mtp_head=False, use_bias=False)
    loader = PretrainLoader(_TinyTokenDataset(), batch_size=2, shuffle=False, drop_last=False)
    suite = MetricSuite(
        [{"type": "perplexity", "log_console": False, "log_tensorboard": False}]
    )
    cfg = TrainConfig(
        precision="fp32",
        max_steps=2,
        batch_size=2,
        eval_every_steps=10,
        save_every_steps=10,
        output_dir=str(tmp_path / "muon_trainer"),
        optimizer={"type": "muon", "lr": 0.01, "adamw_lr": 1e-3},
    )
    trainer = Trainer(cfg, model, loader, metric_suite=suite, device="cpu")
    assert isinstance(trainer.optimizer, Muon)
    summary = trainer.train()
    assert summary["final_step"] == 2
    assert len(summary["loss_history"]) == 2

    scale = trainer.scheduler.get_lr(1) / trainer.scheduler.base_lr
    muon_groups = [g for g in trainer.optimizer.param_groups if g.get("use_muon")]
    adamw_groups = [g for g in trainer.optimizer.param_groups if not g.get("use_muon")]
    assert muon_groups and adamw_groups
    for group in muon_groups:
        assert group["initial_lr"] == pytest.approx(0.01)
        assert group["lr"] == pytest.approx(0.01 * scale)
    for group in adamw_groups:
        assert group["initial_lr"] == pytest.approx(1e-3)
        assert group["lr"] == pytest.approx(1e-3 * scale)
        assert group["lr"] < muon_groups[0]["lr"]
