"""Integration tests for StepRunner dynamic loop-depth loss weighting."""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

from helion.training.engine.loop_depth_loss_weight_config import LoopDepthLossWeightConfig
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.adam_w_builder import AdamWBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine


class _ConstantLogitLoopedModel(nn.Module):
    """Tiny stub looped model returning identical logits independent of num_loops."""

    max_loops: int = 8

    def __init__(self, vocab_size: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        del num_loops, kwargs
        return {"logits": self.head(self.embed(input_ids))}


def _make_batch(valid_tokens: int = 16, seed: int = 100) -> dict[str, torch.Tensor]:
    """Build a deterministic (2, 8) microbatch with exact valid_tokens mask."""
    gen = torch.Generator().manual_seed(seed)
    mask = torch.zeros((16,), dtype=torch.float32)
    mask[:valid_tokens] = 1.0
    return {
        "input_ids": torch.randint(0, 32, (2, 8), generator=gen, dtype=torch.long),
        "labels": torch.randint(0, 32, (2, 8), generator=gen, dtype=torch.long),
        "loss_mask": mask.view(2, 8),
        "domain_id": torch.tensor([0, 0], dtype=torch.long),
        "num_bytes": torch.tensor([16, 16], dtype=torch.long),
    }


def _make_runner(model: nn.Module, cfg: TrainConfig) -> StepRunner:
    """Wire AdamW, WarmupCosine, and StepRunner on CPU."""
    optimizer = AdamWBuilder(lr=cfg.lr, weight_decay=cfg.weight_decay).build(model)
    scheduler = WarmupCosine(base_lr=cfg.lr, total_steps=cfg.max_steps or 10)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return StepRunner(
        config=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        domain_names={0: "english"},
        num_params=num_params,
    )


def test_disabled_is_bit_exact_and_omits_weight_keys() -> None:
    """Requirement: enabled=False has 0 diff vs default and omits weight diagnostic keys."""
    torch.manual_seed(7)
    m_def = _ConstantLogitLoopedModel()
    m_off = _ConstantLogitLoopedModel()
    m_off.load_state_dict(m_def.state_dict())

    cfg_def = TrainConfig(precision="fp32", max_steps=4, grad_accum_steps=1, fixed_num_loops=4)
    cfg_off = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fixed_num_loops=4,
        loop_depth_loss_weight=LoopDepthLossWeightConfig(enabled=False),
    )
    loss_def, out_def, _, _ = _make_runner(m_def, cfg_def).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 10), data_wait_seconds=0.0
    )
    loss_off, out_off, _, _ = _make_runner(m_off, cfg_off).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 10), data_wait_seconds=0.0
    )

    assert loss_def == loss_off
    for key in ("main_loss", "z_loss", "grad_norm"):
        assert out_def[key] == out_off[key]
    assert "loop_depth_loss_weight" not in out_off
    assert "loop_depth_loss_weight_max" not in out_off
    for p1, p2 in zip(m_def.parameters(), m_off.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_enabled_scales_grad_norm_while_keeping_main_loss_unscaled() -> None:
    """Requirement: At k=4 vs k=1, grad_norm scales 1.4x while main_loss stays identical."""
    torch.manual_seed(11)
    m1 = _ConstantLogitLoopedModel()
    m4 = _ConstantLogitLoopedModel()
    m4.load_state_dict(m1.state_dict())

    ldw = LoopDepthLossWeightConfig(
        enabled=True,
        mode="proportional",
        normalize_across_step=False,
        scale_aux_losses=False,
    )
    cfg1 = TrainConfig(
        precision="fp32", max_steps=4, grad_accum_steps=1, z_loss_coeff=0.0,
        fixed_num_loops=1, loop_depth_loss_weight=ldw,
    )
    cfg4 = TrainConfig(
        precision="fp32", max_steps=4, grad_accum_steps=1, z_loss_coeff=0.0,
        fixed_num_loops=4, loop_depth_loss_weight=ldw,
    )
    _, out1, _, _ = _make_runner(m1, cfg1).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 20), data_wait_seconds=0.0
    )
    _, out4, _, _ = _make_runner(m4, cfg4).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 20), data_wait_seconds=0.0
    )

    assert out4["grad_norm"] / out1["grad_norm"] == pytest.approx(1.4, rel=1e-5)
    assert out4["main_loss"] == out1["main_loss"]
    assert torch.equal(out4["per_token_loss"], out1["per_token_loss"])
    assert out4["loop_depth_loss_weight"] == pytest.approx(1.4)
    assert out4["loop_depth_loss_weight_max"] == pytest.approx(1.4)


def test_normalize_across_step_equal_and_unequal_tokens() -> None:
    """Requirement: normalize_across_step yields mean weight 1.0 and max > 1.0."""
    ldw = LoopDepthLossWeightConfig(
        enabled=True, mode="proportional", normalize_across_step=True
    )
    cfg = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=4,
        use_mixed_depth_loops=True,
        ensure_these_k_everystep=[1],
        mixed_depth_loop_choices=[2, 4, 6, 8],
        loop_depth_loss_weight=ldw,
    )

    for token_counts in ([16, 16, 16, 16], [16, 12, 8, 4]):
        torch.manual_seed(19)
        batches = iter(
            _make_batch(cnt, 30 + i) for i, cnt in enumerate(token_counts)
        )
        _, out, _, _ = _make_runner(_ConstantLogitLoopedModel(), cfg).run_step(
            step=1, next_batch_fn=batches.__next__, data_wait_seconds=0.0
        )
        assert out["loop_depth_loss_weight"] == pytest.approx(1.0, rel=1e-5)
        assert out["loop_depth_loss_weight_max"] > 1.0


def test_scale_aux_losses_false_vs_true_with_z_loss() -> None:
    """Requirement: scale_aux_losses controls whether z_loss is multiplied by loop weight."""
    torch.manual_seed(23)
    m_false = _ConstantLogitLoopedModel()
    m_true = _ConstantLogitLoopedModel()
    m_true.load_state_dict(m_false.state_dict())

    cfg_false = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        z_loss_coeff=0.1,
        fixed_num_loops=4,
        loop_depth_loss_weight=LoopDepthLossWeightConfig(
            enabled=True, mode="proportional", scale_aux_losses=False
        ),
    )
    cfg_true = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        z_loss_coeff=0.1,
        fixed_num_loops=4,
        loop_depth_loss_weight=LoopDepthLossWeightConfig(
            enabled=True, mode="proportional", scale_aux_losses=True
        ),
    )
    loss_f, out_f, _, _ = _make_runner(m_false, cfg_false).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 40), data_wait_seconds=0.0
    )
    loss_t, out_t, _, _ = _make_runner(m_true, cfg_true).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 40), data_wait_seconds=0.0
    )

    assert out_f["main_loss"] == pytest.approx(out_t["main_loss"], rel=1e-6)
    assert loss_f == pytest.approx(out_f["main_loss"] * 1.4 + out_f["z_loss"], rel=1e-5)
    assert loss_t == pytest.approx((out_t["main_loss"] + out_t["z_loss"]) * 1.4, rel=1e-5)


def test_bidirectional_checkpoint_roundtrip() -> None:
    """Requirement: state_dict keys identical and strict=True loads both directions."""
    torch.manual_seed(31)
    m_off = _ConstantLogitLoopedModel()
    m_on = _ConstantLogitLoopedModel()
    m_on.load_state_dict(m_off.state_dict())

    cfg_off = TrainConfig(precision="fp32", max_steps=4, grad_accum_steps=1, fixed_num_loops=4)
    cfg_on = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fixed_num_loops=4,
        loop_depth_loss_weight=LoopDepthLossWeightConfig(enabled=True),
    )
    _make_runner(m_off, cfg_off).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 50), data_wait_seconds=0.0
    )
    _make_runner(m_on, cfg_on).run_step(
        step=1, next_batch_fn=lambda: _make_batch(16, 50), data_wait_seconds=0.0
    )

    assert set(m_off.state_dict().keys()) == set(m_on.state_dict().keys())
    m_off.load_state_dict(m_on.state_dict(), strict=True)
    m_on.load_state_dict(m_off.state_dict(), strict=True)


def test_pretrain_metrics_yaml_registers_loop_depth_loss_weight() -> None:
    """Requirement: configs/metrics/pretrain.yaml registers loop_depth_loss_weight."""
    raw = yaml.safe_load(Path("configs/metrics/pretrain.yaml").read_text(encoding="utf-8"))
    by_type = {entry["type"]: entry for entry in raw["metrics"]}
    assert "loop_depth_loss_weight" in by_type
    entry = by_type["loop_depth_loss_weight"]
    assert entry["log_console"] is False
    assert entry["log_tensorboard"] is True
    assert entry["every_n_steps"] == 25
