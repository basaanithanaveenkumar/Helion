"""Unit and StepRunner integration tests for OnlineDepthDistiller."""

import math
from typing import Any

import pytest
import torch

from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy
from helion.nn.models.llm.elr_looped_lm import ElrLoopedLM
from helion.training.engine.online_depth_distill_config import OnlineDepthDistillConfig
from helion.training.engine.online_depth_distiller import OnlineDepthDistiller
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.adam_w_builder import AdamWBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine


def _tiny_elr(seed: int = 42) -> ElrLoopedLM:
    """Build a tiny deterministic ElrLoopedLM for CPU integration tests."""
    torch.manual_seed(seed)
    return ElrLoopedLM(
        vocab_size=64, model_dim=16, num_heads=2, num_kv_heads=2, ffn_hidden_dim=32,
        num_prelude_layers=1, num_core_layers=1, num_coda_layers=1, num_loops=2, max_loops=4,
        d_cond=8, low_rank=4, prelude_use_moe=False, core_use_moe=False, coda_use_moe=False,
    )


def _make_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    """Build a deterministic synthetic microbatch."""
    gen = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(0, 64, (2, 8), generator=gen, dtype=torch.long),
        "labels": torch.randint(0, 64, (2, 8), generator=gen, dtype=torch.long),
        "loss_mask": torch.ones((2, 8), dtype=torch.float32),
        "domain_id": torch.zeros(2, dtype=torch.long),
        "num_bytes": torch.tensor([16, 16], dtype=torch.long),
    }


def _make_runner(model: ElrLoopedLM, cfg: TrainConfig) -> StepRunner:
    """Wire optimizer, schedule, and StepRunner for CPU integration tests."""
    opt = AdamWBuilder(lr=cfg.lr, weight_decay=0.0).build(model)
    sched = WarmupCosine(base_lr=cfg.lr, total_steps=cfg.max_steps or 10)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return StepRunner(
        config=cfg,
        model=model,
        optimizer=opt,
        scheduler=sched,
        device=torch.device("cpu"),
        domain_names={0: "english"},
        num_params=num_params,
    )


def test_should_distill_disabled_and_schedule_modes() -> None:
    """Verifies should_distill across disabled, start_step, and all 3 schedule modes."""
    ce, fused = CrossEntropyLoss(), FusedLinearCrossEntropy()
    disabled = OnlineDepthDistiller(OnlineDepthDistillConfig(enabled=False), fused, ce)
    assert not disabled.should_distill(10, in_cooldown=True, warmup_end_step=0)

    every = OnlineDepthDistiller(
        OnlineDepthDistillConfig(enabled=True, schedule_mode="every_step", start_step=5), fused, ce
    )
    assert not every.should_distill(5, in_cooldown=False, warmup_end_step=2)
    assert every.should_distill(6, in_cooldown=False, warmup_end_step=2)

    periodic = OnlineDepthDistiller(
        OnlineDepthDistillConfig(enabled=True, schedule_mode="every_n_steps", every_n_steps=3),
        fused,
        ce,
    )
    assert not periodic.should_distill(2, in_cooldown=False, warmup_end_step=2)
    assert periodic.should_distill(3, in_cooldown=False, warmup_end_step=2)
    assert not periodic.should_distill(4, in_cooldown=False, warmup_end_step=2)
    assert periodic.should_distill(6, in_cooldown=False, warmup_end_step=2)

    cd = OnlineDepthDistiller(
        OnlineDepthDistillConfig(enabled=True, schedule_mode="cooldown_only"), fused, ce
    )
    assert not cd.should_distill(5, in_cooldown=False, warmup_end_step=2)
    assert cd.should_distill(5, in_cooldown=True, warmup_end_step=2)


def test_evaluate_gate_thresholds_and_edge_cases() -> None:
    """Verifies per-sample CE/PPL improvement gating, empty masks, and non-finite CEs."""
    cfg = OnlineDepthDistillConfig(
        enabled=True,
        student_loops=1,
        teacher_loops=4,
        compare_loops=[1, 2, 4],
        min_loss_improvement_pct=10.0,
        min_ppl_improvement_pct=20.0,
    )
    distiller = OnlineDepthDistiller(cfg, FusedLinearCrossEntropy(), CrossEntropyLoss())
    # Sample 0: best_other=4.0, teacher=3.0 -> loss +25%, ppl +63% -> qualifies
    # Sample 1: best_other=4.0, teacher=3.9 -> loss +2.5% -> fails
    # Sample 2: no valid tokens -> fails
    # Sample 3: teacher=inf -> fails
    ce_by_k = {
        1: torch.tensor([5.0, 4.5, 4.0, 4.0]),
        2: torch.tensor([4.0, 4.0, 4.0, 4.0]),
        4: torch.tensor([3.0, 3.9, 2.0, float("inf")]),
    }
    valid = torch.tensor([[True, True], [True, True], [False, False], [True, True]])
    out = distiller.evaluate_gate(ce_by_k, valid)
    assert out["qualifies"].tolist() == [True, False, False, False]
    assert out["loss_improv_pct"][0].item() == pytest.approx(25.0, abs=1e-4)
    assert out["accept_frac"].item() == pytest.approx(0.25, abs=1e-6)


def _base_train_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return shared TrainConfig kwargs for mixed-depth online distillation tests."""
    kwargs: dict[str, Any] = {
        "precision": "fp32", "max_steps": 4, "grad_accum_steps": 2, "lr": 1e-3,
        "use_mixed_depth_loops": True, "mixed_depth_mode": "warmup_then_sample",
        "mixed_depth_warmup_steps": 0, "mixed_depth_loop_choices": [2, 4],
        "ensure_these_k_everystep": [1],
    }
    kwargs.update(overrides)
    return kwargs


def test_step_runner_disabled_is_bit_exact_invariant() -> None:
    """enabled=False produces bit-exact loss and parameters vs default TrainConfig."""
    m_base, m_off = _tiny_elr(42), _tiny_elr(42)
    r_base = _make_runner(m_base, TrainConfig(**_base_train_kwargs()))
    r_off = _make_runner(
        m_off,
        TrainConfig(**_base_train_kwargs(online_depth_distill=OnlineDepthDistillConfig(enabled=False))),
    )
    loss_a, _, _, _ = r_base.run_step(1, lambda: _make_batch(1), 0.0)
    loss_b, _, _, _ = r_off.run_step(1, lambda: _make_batch(1), 0.0)
    assert loss_a == loss_b
    for (_, p_a), (_, p_b) in zip(
        m_base.named_parameters(), m_off.named_parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)


@pytest.mark.parametrize("keep_student_ce", [True, False])
def test_step_runner_joint_ce_and_online_distillation(keep_student_ce: bool) -> None:
    """Joint CE + online distillation (k=4 -> k=1) runs cleanly for keep_student_ce True/False."""
    model = _tiny_elr(7)
    distill_cfg = OnlineDepthDistillConfig(
        enabled=True, schedule_mode="every_step", start_step=0, student_loops=1, teacher_loops=4,
        compare_loops=[1, 2, 4], min_loss_improvement_pct=0.0, min_ppl_improvement_pct=0.0,
        keep_student_ce=keep_student_ce, chunk_size=4,
    )
    cfg = TrainConfig(**_base_train_kwargs(online_depth_distill=distill_cfg))
    loss_val, batch_out, _, _ = _make_runner(model, cfg).run_step(1, lambda: _make_batch(2), 0.0)
    assert math.isfinite(loss_val)
    assert "online_distill_kl" in batch_out
    assert "online_distill_accept_frac" in batch_out


def test_step_runner_zero_qualifying_samples_and_schedule_modes() -> None:
    """High thresholds yield accept_frac=0 early exit; schedule modes gate distillation steps."""
    model = _tiny_elr(9)
    distill_cfg = OnlineDepthDistillConfig(
        enabled=True, schedule_mode="every_n_steps", every_n_steps=2, start_step=0,
        student_loops=1, teacher_loops=4, compare_loops=[1, 2, 4],
        min_loss_improvement_pct=99.0, min_ppl_improvement_pct=99.0, chunk_size=4,
    )
    cfg = TrainConfig(**_base_train_kwargs(online_depth_distill=distill_cfg))
    runner = _make_runner(model, cfg)
    _, out_s1, _, _ = runner.run_step(1, lambda: _make_batch(3), 0.0)
    _, out_s2, _, _ = runner.run_step(2, lambda: _make_batch(3), 0.0)
    assert out_s1["online_distill_accept_frac"] == 0.0
    assert out_s1["online_distill_kl"] == 0.0
    assert "online_distill_kl" not in out_s2
