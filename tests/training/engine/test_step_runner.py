"""Unit tests for StepRunner micro-batched training step execution (§5 M3 & M4)."""

import importlib
import inspect
import math
import pkgutil
from typing import Any

import pytest
import torch
import torch.nn as nn
from loguru import logger

import helion.losses
import helion.nn
from helion.core.errors.gradient_flow_error import GradientFlowError
from helion.core.registry import MODELS
from helion.nn.models.llm.elr_looped_lm import ElrLoopedLM
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.adam_w_builder import AdamWBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine


def _build_tiny_model(**overrides: Any) -> nn.Module:
    """Build a tiny deterministic 2-layer HelionLM for CPU step tests."""
    for pkg in (helion.nn, helion.losses):
        for mod_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(mod_info.name)
    cfg: dict[str, Any] = {
        "type": "helion_lm",
        "vocab_size": 128,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "first_k_dense_layers": 2,
        "num_routed_experts": 4,
        "num_shared_experts": 1,
        "top_k": 2,
        "expert_hidden_dim": 32,
        "max_seq_len": 32,
        "positional_encoding": "rope",
        "use_qk_norm": True,
        "use_mtp_head": False,
        "mtp_num_offsets": 4,
        "logit_softcap": None,
        "dropout": 0.0,
        "tie_embeddings": False,
    }
    cfg.update(overrides)
    cls = MODELS.get("helion_lm")
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


def _make_distinct_microbatch(call_idx: int) -> dict[str, torch.Tensor]:
    """Build distinct microbatches (14 vs 10 valid tokens; domain 0 vs domain 1)."""
    gen = torch.Generator().manual_seed(200 + call_idx)
    loss_mask = torch.ones((2, 8), dtype=torch.float32)
    domain_val = 0 if call_idx == 1 else 1
    if call_idx == 1:
        loss_mask[1, -2:] = 0.0  # 14 valid tokens
    else:
        loss_mask[0, -3:] = 0.0
        loss_mask[1, -3:] = 0.0  # 10 valid tokens
    return {
        "input_ids": torch.randint(0, 96, (2, 8), generator=gen, dtype=torch.long),
        "labels": torch.randint(0, 96, (2, 8), generator=gen, dtype=torch.long),
        "loss_mask": loss_mask,
        "domain_id": torch.tensor([domain_val, domain_val], dtype=torch.long),
        "num_bytes": torch.tensor([24, 20], dtype=torch.long),
    }


def _make_runner(model: nn.Module, cfg: TrainConfig) -> StepRunner:
    """Wire optimizer, schedule, and StepRunner for a tiny model."""
    optimizer = AdamWBuilder(lr=cfg.lr, weight_decay=cfg.weight_decay).build(model)
    scheduler = WarmupCosine(base_lr=cfg.lr, total_steps=cfg.max_steps)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return StepRunner(
        config=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        domain_names={0: "english", 1: "code"},
        num_params=num_params,
    )


def test_step_runner_aggregates_all_microbatches_under_grad_accum() -> None:
    """Requirement: M4 StepRunner — aggregates tokens, loss, domains, wait across microbatches."""
    torch.manual_seed(42)
    model = _build_tiny_model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    cfg = TrainConfig(precision="fp32", max_steps=10, batch_size=2, grad_accum_steps=2, lr=1e-3)
    runner = _make_runner(model, cfg)

    calls = 0
    waits = iter([0.010, 0.025])

    def _next_batch() -> dict[str, torch.Tensor]:
        nonlocal calls
        calls += 1
        return _make_distinct_microbatch(calls)

    loss_val, batch_out, probe, attn = runner.run_step(
        step=1,
        next_batch_fn=_next_batch,
        data_wait_seconds=lambda: next(waits),
        inspect_grads=True,
    )
    assert calls == 2
    assert isinstance(loss_val, float) and math.isfinite(loss_val) and loss_val > 0.0
    # Must aggregate BOTH microbatches (14 + 10 = 24 tokens; 2 + 2 = 4 rows; domains {0, 1}).
    assert int(batch_out["num_tokens"]) == 24
    assert batch_out["per_token_loss"].shape[0] == 4
    assert batch_out["domain_id"].shape[0] == 4
    assert set(batch_out["domain_id"].tolist()) == {0, 1}
    assert batch_out["data_wait_seconds"] == pytest.approx(0.035, abs=1e-7)
    assert probe["is_healthy"] is True and isinstance(attn, torch.Tensor)
    assert any(not torch.allclose(before[n], p) for n, p in model.named_parameters())


def test_step_runner_moe_updates_router_bias_and_applies_aux_coeff() -> None:
    """Requirement: §5 M3/M4 MoE — emits expert_load, updates expert_bias, scales moe_aux_coeff."""
    torch.manual_seed(42)
    moe_model = _build_tiny_model(use_moe=True, num_layers=2, first_k_dense_layers=1)
    init_state = {k: v.detach().clone() for k, v in moe_model.state_dict().items()}
    bias_keys = [k for k, _ in moe_model.named_buffers() if "expert_bias" in k]
    assert len(bias_keys) == 1

    cfg_no_aux = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        moe_aux_coeff=0.0,
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    loss_no_aux, batch_out, _, _ = _make_runner(moe_model, cfg_no_aux).run_step(
        step=1,
        next_batch_fn=lambda: _make_distinct_microbatch(1),
        data_wait_seconds=0.0,
    )
    assert len(batch_out["expert_load"]) == 1 and batch_out["expert_load"][0].numel() == 4
    updated_bias = dict(moe_model.named_buffers())[bias_keys[0]]
    assert not torch.allclose(init_state[bias_keys[0]], updated_bias)

    moe_aux_model = _build_tiny_model(use_moe=True, num_layers=2, first_k_dense_layers=1)
    moe_aux_model.load_state_dict(init_state)
    cfg_with_aux = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        moe_aux_coeff=5.0,
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    loss_with_aux, _, _, _ = _make_runner(moe_aux_model, cfg_with_aux).run_step(
        step=1,
        next_batch_fn=lambda: _make_distinct_microbatch(1),
        data_wait_seconds=0.0,
    )
    assert loss_with_aux > loss_no_aux


def test_step_runner_strict_grad_flow_detects_disconnected_param() -> None:
    """Requirement: M4 StepRunner — strict_grad_flow=True raises GradientFlowError on orphan."""
    torch.manual_seed(42)
    model = _build_tiny_model()
    model.orphan_weight = nn.Parameter(torch.ones(4))
    cfg = TrainConfig(precision="fp32", max_steps=4, grad_accum_steps=1, strict_grad_flow=True)
    runner = _make_runner(model, cfg)
    with pytest.raises(GradientFlowError):
        runner.run_step(1, lambda: _make_distinct_microbatch(1), 0.0)


def test_step_runner_weights_grad_accum_by_valid_tokens() -> None:
    """Requirement: unequal valid token counts across micro-batches match one combined batch."""
    mb1, mb2 = _make_distinct_microbatch(1), _make_distinct_microbatch(2)
    combined = {k: torch.cat([mb1[k], mb2[k]], dim=0) for k in mb1}

    torch.manual_seed(42)
    model_accum = _build_tiny_model()
    init_state = {k: v.detach().clone() for k, v in model_accum.state_dict().items()}
    cfg_accum = TrainConfig(precision="fp32", max_steps=4, grad_accum_steps=2, lr=1e-3)
    batches = iter([mb1, mb2])
    loss_accum, _, _, _ = _make_runner(model_accum, cfg_accum).run_step(
        step=1, next_batch_fn=lambda: next(batches), data_wait_seconds=0.0
    )

    model_full = _build_tiny_model()
    model_full.load_state_dict(init_state)
    cfg_full = TrainConfig(precision="fp32", max_steps=4, grad_accum_steps=1, lr=1e-3)
    loss_full, _, _, _ = _make_runner(model_full, cfg_full).run_step(
        step=1, next_batch_fn=lambda: combined, data_wait_seconds=0.0
    )

    assert loss_accum == pytest.approx(loss_full, rel=1e-5, abs=1e-6)
    for (name, p_a), (_, p_f) in zip(
        model_accum.named_parameters(), model_full.named_parameters(), strict=True
    ):
        assert torch.allclose(p_a, p_f, rtol=1e-4, atol=1e-5), f"Mismatch in {name}"


def test_step_runner_mixed_depth_schedule_and_loop_probe() -> None:
    """Mixed-depth loop schedule warms up at 1 loop, then samples in [1, max_loops] with probe."""
    torch.manual_seed(42)
    model = ElrLoopedLM(
        vocab_size=128,
        model_dim=16,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loops=2,
        max_loops=4,
        d_cond=8,
        low_rank=4,
        prelude_use_moe=False,
        core_use_moe=False,
        coda_use_moe=False,
        max_seq_len=16,
    )
    cfg = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        lr=1e-3,
        strict_grad_flow=False,
        use_mixed_depth_loops=True,
        mixed_depth_warmup_fraction=0.5,
    )
    runner = _make_runner(model, cfg)

    for step in range(1, 5):
        loss_val, batch_out, _, _ = runner.run_step(
            step=step,
            next_batch_fn=lambda: _make_distinct_microbatch(1),
            data_wait_seconds=0.0,
        )
        assert math.isfinite(loss_val)
        if step <= 2:
            assert batch_out["active_loops"] == 1.0
        else:
            assert 1.0 <= batch_out["active_loops"] <= 4.0
        # Loop-health stats (fp32 state norms + per-param .item() syncs) run on diag steps only.
        for key in ("loop/dead_grad_count", "loop/act_rms_max", "loop/is_blowing_up"):
            assert (key in batch_out) == (step == 1)


def test_step_runner_warmup_fraction_one_forces_k1_when_total_steps_none() -> None:
    """warmup_then_sample with warmup_fraction=1.0 forces k=1 even when total_steps is None."""
    torch.manual_seed(42)
    model = ElrLoopedLM(
        vocab_size=128,
        model_dim=16,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loops=2,
        max_loops=4,
        d_cond=8,
        low_rank=4,
        prelude_use_moe=False,
        core_use_moe=False,
        coda_use_moe=False,
        max_seq_len=16,
    )
    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        grad_accum_steps=1,
        strict_grad_flow=False,
        use_mixed_depth_loops=True,
        mixed_depth_mode="warmup_then_sample",
        mixed_depth_warmup_fraction=1.0,
    )
    runner = _make_runner(model, cfg)
    assert runner.total_steps is None
    for step in range(1, 20):
        assert runner._select_num_loops(step) == 1


def test_step_runner_within_step_k1_override_rotates_and_averages() -> None:
    """ELR Sec 3.2: rotating fraction of microbatches per step is forced to k=1."""
    torch.manual_seed(42)
    model = ElrLoopedLM(
        vocab_size=128, model_dim=16, num_heads=2, num_kv_heads=2, ffn_hidden_dim=32,
        num_prelude_layers=1, num_core_layers=1, num_coda_layers=1, num_loops=2, max_loops=4,
        d_cond=8, low_rank=4, prelude_use_moe=False, core_use_moe=False, coda_use_moe=False,
        max_seq_len=16,
    )
    cfg = TrainConfig(
        precision="fp32", max_steps=4, grad_accum_steps=4, strict_grad_flow=False,
        use_mixed_depth_loops=True, mixed_depth_mode="uniform",
        mixed_depth_k1_override_fraction=0.25,
    )
    runner = _make_runner(model, cfg)
    step1 = [runner._microbatch_loops(1, i, 4, 4) for i in range(4)]
    step2 = [runner._microbatch_loops(2, i, 4, 4) for i in range(4)]
    assert step1 == [1, 4, 4, 4]
    assert step2 == [4, 1, 4, 4]
    assert runner._microbatch_loops(1, 0, 4, 1) == 1
    assert runner._microbatch_loops(1, 0, 1, 4) == 4


def test_step_runner_alternating_mixed_depth_schedule() -> None:
    """Alternating mixed-depth schedule cycles between 1-loop and sampled-loop phases."""
    torch.manual_seed(42)
    model = ElrLoopedLM(
        vocab_size=128,
        model_dim=16,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loops=2,
        max_loops=4,
        d_cond=8,
        low_rank=4,
        prelude_use_moe=False,
        core_use_moe=False,
        coda_use_moe=False,
        max_seq_len=16,
    )
    cfg = TrainConfig(
        precision="fp32",
        max_steps=6,
        grad_accum_steps=1,
        lr=1e-3,
        strict_grad_flow=False,
        use_mixed_depth_loops=True,
        mixed_depth_mode="alternating",
        mixed_depth_phase_steps=2,
    )
    runner = _make_runner(model, cfg)

    for step in range(1, 7):
        loss_val, batch_out, _, _ = runner.run_step(
            step=step,
            next_batch_fn=lambda: _make_distinct_microbatch(1),
            data_wait_seconds=0.0,
        )
        assert math.isfinite(loss_val)
        if step in (1, 2, 5, 6):
            assert batch_out["active_loops"] == 1.0
        else:
            assert 1.0 <= batch_out["active_loops"] <= 4.0


def test_step_runner_alternating_respects_k1_prob_when_total_steps_none() -> None:
    """Alternating mode switches every phase_steps and applies mixed_depth_k1_prob."""
    model = _build_tiny_model()
    model.max_loops = 4  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        use_mixed_depth_loops=True,
        mixed_depth_mode="alternating",
        mixed_depth_phase_steps=1000,
        mixed_depth_k1_prob=0.4,
        seed=7,
    )
    runner = _make_runner(model, cfg)
    assert runner.total_steps is None
    assert all(runner._select_num_loops(s) == 1 for s in (1, 500, 1000, 2001, 3000))
    sampled = [runner._select_num_loops(s) for s in range(1001, 2001)]
    k1_rate = sum(1 for k in sampled if k == 1) / len(sampled)
    assert 0.34 <= k1_rate <= 0.46
    assert set(sampled) == {1, 2, 3, 4}


def test_step_runner_depth_lr_scaling_and_phase_rewarmup() -> None:
    """inv_sqrt_k scales LR by 1/sqrt(k) and phase_rewarmup ramps at phase 1 entry."""
    model = _build_tiny_model()
    model.max_loops = 4  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        use_mixed_depth_loops=True,
        mixed_depth_mode="alternating",
        mixed_depth_phase_steps=1000,
        depth_lr_scaling="inv_sqrt_k",
        phase_rewarmup_steps=200,
        phase_rewarmup_start_scale=0.1,
    )
    runner = _make_runner(model, cfg)
    assert runner._lr_multiplier(step=1, num_loops=1) == pytest.approx(1.0)
    assert runner._lr_multiplier(step=1001, num_loops=4) == pytest.approx(
        0.5 * (0.1 + 0.9 / 200.0)
    )
    assert runner._lr_multiplier(step=1201, num_loops=4) == pytest.approx(0.5)


def test_step_runner_k1_override_matches_fraction_even_below_one_microbatch() -> None:
    """f=0.1 with 2 microbatches overrides ~10% of microbatches long-run, not a forced 50%."""
    model = ElrLoopedLM(
        vocab_size=128, model_dim=16, num_heads=2, num_kv_heads=2, ffn_hidden_dim=32,
        num_prelude_layers=1, num_core_layers=1, num_coda_layers=1, num_loops=2, max_loops=4,
        d_cond=8, low_rank=4, prelude_use_moe=False, core_use_moe=False, coda_use_moe=False,
        max_seq_len=16,
    )
    cfg = TrainConfig(
        precision="fp32", max_steps=100, grad_accum_steps=2, strict_grad_flow=False,
        use_mixed_depth_loops=True, mixed_depth_k1_override_fraction=0.1,
    )
    runner = _make_runner(model, cfg)
    overridden = sum(
        runner._microbatch_loops(step, i, 2, 4) == 1 for step in range(1, 101) for i in range(2)
    )
    assert overridden == 20  # 10% of 200 microbatches, exactly
    # and never both microbatches in one step (the k>1 gradient must stay in the update)
    assert all(
        sum(runner._microbatch_loops(s, i, 2, 4) == 1 for i in range(2)) <= 1 for s in range(1, 101)
    )


def test_step_runner_select_num_loops_custom_choices_and_max_loops_filtering() -> None:
    """mixed_depth_loop_choices samples uniformly, filters by max_loops, and errors if empty."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=200,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_loop_choices=[1, 2, 4, 8],
        seed=42,
    )
    runner = _make_runner(model, cfg)
    draws = [runner._select_num_loops(step) for step in range(1, 201)]
    assert set(draws) == {1, 2, 4, 8}

    model.max_loops = 4  # type: ignore[assignment]
    filtered_draws = [runner._select_num_loops(step) for step in range(1, 201)]
    assert set(filtered_draws) == {1, 2, 4}

    cfg_too_high = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_loop_choices=[6, 8],
        seed=42,
    )
    runner_too_high = _make_runner(model, cfg_too_high)
    with pytest.raises(ValueError, match="mixed_depth_loop_choices"):
        runner_too_high._select_num_loops(1)


@pytest.mark.parametrize("grad_accum", [2, 4])
@pytest.mark.parametrize("frac", [0.0, 0.1])
def test_step_runner_ensure_these_k_everystep_single_guarantees_and_rotates(
    grad_accum: int, frac: float
) -> None:
    """ensure_these_k_everystep=[1] guarantees >=1 k=1 microbatch every step and rotates slots."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=40,
        grad_accum_steps=grad_accum,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_k1_override_fraction=frac,
        ensure_these_k_everystep=[1],
    )
    runner = _make_runner(model, cfg)
    k1_slots: set[int] = set()
    for step in range(1, 41):
        loops = [runner._microbatch_loops(step, idx, grad_accum, 8) for idx in range(grad_accum)]
        k1_indices = [idx for idx, k in enumerate(loops) if k == 1]
        assert 1 <= len(k1_indices) <= grad_accum - 1
        k1_slots.update(k1_indices)
    assert k1_slots == set(range(grad_accum))


def test_step_runner_ensure_these_k_everystep_multi_guarantees_rotates_and_caps() -> None:
    """ensure_these_k_everystep=[1, 2] guarantees both at accum=4 and fills all slots at accum=2."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg4 = TrainConfig(
        precision="fp32",
        max_steps=40,
        grad_accum_steps=4,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        ensure_these_k_everystep=[1, 2],
    )
    runner4 = _make_runner(model, cfg4)
    k1_slots: set[int] = set()
    k2_slots: set[int] = set()
    for step in range(1, 41):
        loops = [runner4._microbatch_loops(step, idx, 4, 8) for idx in range(4)]
        assert 1 in loops and 2 in loops and 8 in loops
        k1_slots.update(idx for idx, k in enumerate(loops) if k == 1)
        k2_slots.update(idx for idx, k in enumerate(loops) if k == 2)
    assert k1_slots == {0, 1, 2, 3}
    assert k2_slots == {0, 1, 2, 3}

    cfg2 = TrainConfig(
        precision="fp32",
        max_steps=20,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        ensure_these_k_everystep=[1, 2],
    )
    runner2 = _make_runner(model, cfg2)
    perms: set[tuple[int, ...]] = set()
    for step in range(1, 21):
        loops = [runner2._microbatch_loops(step, idx, 2, 8) for idx in range(2)]
        assert sorted(loops) == [1, 2]
        perms.add(tuple(loops))
    assert perms == {(1, 2), (2, 1)}


@pytest.mark.parametrize("grad_accum", [2, 4, 8])
def test_step_runner_full_set_shuffled_uncorrelated_with_domains(grad_accum: int) -> None:
    """Full-set ensure_these_k_everystep shuffles equally and decorrelates domains for any accum."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=200,
        grad_accum_steps=grad_accum,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_loop_choices=[1, 2, 4, 8],
        mixed_depth_k1_override_fraction=0.0,
        ensure_these_k_everystep=[1, 2, 4, 8],
        seed=42,
    )
    warnings = _capture_init_warnings(cfg)
    if grad_accum == 2:
        assert len(warnings) == 1 and "shuffled bag" in warnings[0]
    else:
        assert warnings == []

    runner = _make_runner(model, cfg)
    runner_repeat = _make_runner(model, cfg)
    domains = ("english", "code", "math")
    depths = (1, 2, 4, 8)
    perms: set[tuple[int, ...]] = set()
    k_counts: dict[int, int] = {k: 0 for k in depths}
    domain_counts: dict[int, dict[str, int]] = {k: {d: 0 for d in domains} for k in depths}
    slot_counts: dict[int, dict[int, int]] = {k: {s: 0 for s in range(grad_accum)} for k in depths}
    step_plans: list[list[int]] = []

    for step in range(1, 201):
        loops = [runner._microbatch_loops(step, idx, grad_accum, 8) for idx in range(grad_accum)]
        repeat = [
            runner_repeat._microbatch_loops(step, idx, grad_accum, 8) for idx in range(grad_accum)
        ]
        assert loops == repeat
        step_plans.append(loops)
        perms.add(tuple(loops))
        if grad_accum == 2:
            assert len(set(loops)) == 2
        elif grad_accum == 4:
            assert sorted(loops) == [1, 2, 4, 8]
        else:
            assert sorted(loops) == [1, 1, 2, 2, 4, 4, 8, 8]
        for idx, k in enumerate(loops):
            k_counts[k] += 1
            domain_counts[k][domains[(step * grad_accum + idx) % 3]] += 1
            slot_counts[k][idx] += 1

    if grad_accum == 2:
        for i in range(0, 200, 2):
            assert sorted(step_plans[i] + step_plans[i + 1]) == [1, 2, 4, 8]
    elif grad_accum == 8:
        assert any(sorted(p[:4]) != [1, 2, 4, 8] for p in step_plans)

    assert len(perms) >= (8 if grad_accum == 2 else 10)
    expected_per_k = (200 * grad_accum) // 4
    min_domain = int(0.6 * (expected_per_k / 3.0))
    for k in depths:
        assert k_counts[k] == expected_per_k
        for d in domains:
            assert domain_counts[k][d] >= min_domain, (
                f"accum={grad_accum} k={k} domain={d} count={domain_counts[k][d]}"
            )
        for slot in range(grad_accum):
            assert slot_counts[k][slot] > 0, f"accum={grad_accum} k={k} missed slot={slot}"


@pytest.mark.parametrize("grad_accum", [2, 4, 8])
def test_step_runner_anchor_k1_with_choice_bag_across_accum(grad_accum: int) -> None:
    """Anchor k=1 + shuffled choice bag [2, 4, 8] balances depths, domains, and slots."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=180,
        grad_accum_steps=grad_accum,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_loop_choices=[2, 4, 8],
        mixed_depth_k1_override_fraction=0.0,
        ensure_these_k_everystep=[1],
        seed=42,
    )
    runner = _make_runner(model, cfg)
    runner_repeat = _make_runner(model, cfg)
    domains = ("english", "code", "math")
    depths = (1, 2, 4, 8)
    k_counts: dict[int, int] = {k: 0 for k in depths}
    domain_counts: dict[int, dict[str, int]] = {k: {d: 0 for d in domains} for k in depths}
    slot_counts: dict[int, dict[int, int]] = {k: {s: 0 for s in range(grad_accum)} for k in depths}

    for step in range(1, 181):
        loops = [runner._microbatch_loops(step, idx, grad_accum, 8) for idx in range(grad_accum)]
        repeat = [
            runner_repeat._microbatch_loops(step, idx, grad_accum, 8) for idx in range(grad_accum)
        ]
        assert loops == repeat
        assert loops.count(1) == 1
        if grad_accum == 4:
            assert sorted(loops) == [1, 2, 4, 8]
        elif grad_accum == 8:
            for choice in (2, 4, 8):
                assert loops.count(choice) in (1, 2, 3)
        for idx, k in enumerate(loops):
            k_counts[k] += 1
            domain_counts[k][domains[(step * grad_accum + idx) % 3]] += 1
            slot_counts[k][idx] += 1

    assert k_counts[1] == 180
    expected_choice = (180 * (grad_accum - 1)) // 3
    for choice in (2, 4, 8):
        assert k_counts[choice] == expected_choice

    for k in depths:
        min_domain = int(0.6 * (k_counts[k] / 3.0))
        for d in domains:
            assert domain_counts[k][d] >= min_domain, (
                f"accum={grad_accum} k={k} domain={d} count={domain_counts[k][d]}"
            )
        for slot in range(grad_accum):
            assert slot_counts[k][slot] > 0, f"accum={grad_accum} k={k} missed slot={slot}"


def _capture_init_warnings(cfg: TrainConfig) -> list[str]:
    """Instantiate StepRunner with a looped tiny model and return captured WARNING messages."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    messages: list[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        _make_runner(model, cfg)
    finally:
        logger.remove(sink_id)
    return messages


def test_step_runner_warns_when_ensure_k_takes_precedence_over_k1_fraction() -> None:
    """Precedence warning fires when ensure_these_k_everystep and k1_override_fraction coexist."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        ensure_these_k_everystep=[1],
        mixed_depth_k1_override_fraction=0.5,
    )
    warnings = _capture_init_warnings(cfg)
    assert len(warnings) == 1
    assert "takes precedence" in warnings[0]
    assert "ignored" in warnings[0]


def test_step_runner_no_warning_when_ensure_k_active_and_k1_fraction_zero() -> None:
    """No warning fires when ensure_these_k_everystep=[1] is active with k1_override_fraction=0."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        ensure_these_k_everystep=[1],
        mixed_depth_k1_override_fraction=0.0,
    )
    assert _capture_init_warnings(cfg) == []


@pytest.mark.parametrize("frac", [0.5, 0.0])
def test_step_runner_raises_zero_percent_k1_when_accum_one_and_k1_absent(frac: float) -> None:
    """Raises ValueError in TrainConfig and StepRunner when grad_accum_steps=1 excludes k=1."""
    with pytest.raises(ValueError, match=r"never run k=1.*0% of steps"):
        TrainConfig(
            precision="fp32",
            max_steps=10,
            grad_accum_steps=1,
            use_mixed_depth_loops=True,
            mixed_depth_mode="uniform",
            mixed_depth_k1_override_fraction=frac,
            mixed_depth_loop_choices=[2, 4, 8],
        )

    valid_cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_k1_override_fraction=frac,
        mixed_depth_loop_choices=[2, 4, 8],
    )
    bypassed_cfg = valid_cfg.model_copy(update={"grad_accum_steps": 1})
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    with pytest.raises(ValueError, match=r"never run k=1.*0% of steps"):
        _make_runner(model, bypassed_cfg)


def test_step_runner_warns_zero_effect_when_accum_one_and_choices_none() -> None:
    """Warning clarifies 0 effect of mixed_depth_k1_override_fraction when grad_accum_steps=1."""
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=1,
        use_mixed_depth_loops=True,
        mixed_depth_mode="uniform",
        mixed_depth_k1_override_fraction=0.5,
        mixed_depth_loop_choices=None,
    )
    warnings = _capture_init_warnings(cfg)
    assert len(warnings) == 1
    assert "0 effect" in warnings[0]
    assert "grad_accum_steps=1" in warnings[0]


def test_step_runner_warmup_then_sample_warmup_steps_forces_k1_then_samples() -> None:
    """warmup_then_sample with mixed_depth_warmup_steps=5 forces k=1 on 1..5, samples on 6..10."""
    model = _build_tiny_model()
    model.max_loops = 8  # type: ignore[assignment]
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=4,
        use_mixed_depth_loops=True,
        mixed_depth_mode="warmup_then_sample",
        mixed_depth_warmup_steps=5,
        mixed_depth_loop_choices=[2, 4, 6, 8],
        mixed_depth_k1_override_fraction=0.0,
        ensure_these_k_everystep=[1],
        seed=42,
    )
    runner = _make_runner(model, cfg)

    for step in range(1, 6):
        selected = runner._select_num_loops(step)
        loops = [runner._microbatch_loops(step, idx, 4, selected) for idx in range(4)]
        assert loops == [1, 1, 1, 1], f"step {step} expected [1, 1, 1, 1], got {loops}"

    for step in range(6, 11):
        selected = runner._select_num_loops(step)
        loops = [runner._microbatch_loops(step, idx, 4, selected) for idx in range(4)]
        assert 1 in loops, f"step {step} missing anchored k=1 in {loops}"
        others = [k for k in loops if k != 1]
        assert len(others) == 3, f"step {step} expected 3 non-k1 slots, got {loops}"
        assert set(others).issubset({2, 4, 6, 8}), f"step {step} unexpected loops {loops}"


def test_step_runner_micro_step_defers_host_sync_and_merge_computes_exact_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_micro_step avoids .cpu()/.tolist() syncs and _merge_micro_records aggregates exactly."""
    torch.manual_seed(42)
    model = _build_tiny_model()
    cfg = TrainConfig(
        precision="fp32",
        max_steps=4,
        batch_size=2,
        grad_accum_steps=2,
        z_loss_coeff=1e-4,
        lr=1e-3,
    )
    runner = _make_runner(model, cfg)
    mb1, mb2 = _make_distinct_microbatch(1), _make_distinct_microbatch(2)
    w1, w2 = 14.0 / 24.0, 10.0 / 24.0

    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    sync_calls: list[str] = []

    def _spy_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        sync_calls.append("cpu")
        return orig_cpu(self, *args, **kwargs)

    def _spy_tolist(self: torch.Tensor) -> Any:
        sync_calls.append("tolist")
        return orig_tolist(self)

    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)
    monkeypatch.setattr(torch.Tensor, "tolist", _spy_tolist)
    try:
        rec1 = runner._micro_step(mb1, w1)
        rec2 = runner._micro_step(mb2, w2)
    finally:
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
        monkeypatch.setattr(torch.Tensor, "tolist", orig_tolist)

    assert sync_calls == []
    for rec in (rec1, rec2):
        assert isinstance(rec["packed"], torch.Tensor) and rec["packed"].shape == (6,)
        assert isinstance(rec["total_loss"], torch.Tensor) and rec["total_loss"].ndim == 0
        assert math.isfinite(float(rec["total_loss"]))
        assert isinstance(rec["per_token_loss"], torch.Tensor)
        assert isinstance(rec["loss_mask"], torch.Tensor)

    merged = runner._merge_micro_records([rec1, rec2], step=1)
    p1 = rec1["packed"].tolist()
    p2 = rec2["packed"].tolist()
    expected_loss = p1[0] * w1 + p2[0] * w2
    expected_z_loss = p1[1] * w1 + p2[1] * w2
    expected_tokens = p1[3] + p2[3]
    expected_main_loss = (p1[2] + p2[2]) / expected_tokens
    expected_bytes = p1[5] + p2[5]

    assert merged["loss"] == pytest.approx(expected_loss, rel=1e-6, abs=1e-7)
    assert merged["z_loss"] == pytest.approx(expected_z_loss, rel=1e-6, abs=1e-7)
    assert merged["main_loss"] == pytest.approx(expected_main_loss, rel=1e-6, abs=1e-7)
    assert merged["num_tokens"] == pytest.approx(expected_tokens, rel=1e-6, abs=1e-7)
    assert merged["num_bytes"] == pytest.approx(expected_bytes, rel=1e-6, abs=1e-7)
    assert merged["per_token_loss"].device.type == "cpu"
    assert merged["loss_mask"].device.type == "cpu"
    torch.testing.assert_close(
        merged["per_token_loss"],
        torch.cat([rec1["per_token_loss"], rec2["per_token_loss"]], dim=0).cpu(),
    )
    torch.testing.assert_close(
        merged["loss_mask"],
        torch.cat([rec1["loss_mask"], rec2["loss_mask"]], dim=0).cpu(),
    )


def test_step_runner_skips_non_finite_grads_and_tracks_totals() -> None:
    """Non-finite grads (NaN/Inf) skip optimizer.step, clear grads, skip MoE bias, track totals."""
    torch.manual_seed(42)
    model = _build_tiny_model(use_moe=True, num_layers=2, first_k_dense_layers=1)
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=1,
        lr=1e-3,
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    runner = _make_runner(model, cfg)
    before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    before_biases = {
        k: v.detach().clone() for k, v in model.named_buffers() if "expert_bias" in k
    }
    assert len(before_biases) == 1

    target_param = next(p for p in model.parameters() if p.requires_grad)

    for step, bad_val in ((1, float("nan")), (2, float("inf"))):
        handle = target_param.register_hook(
            lambda grad, v=bad_val: torch.full_like(grad, v)
        )
        try:
            _, batch_out, _, _ = runner.run_step(
                step=step,
                next_batch_fn=lambda: _make_distinct_microbatch(1),
                data_wait_seconds=0.0,
            )
        finally:
            handle.remove()

        for name, param in model.named_parameters():
            assert torch.equal(before_params[name], param), f"param {name} mutated on step {step}"
            assert param.grad is None or torch.count_nonzero(param.grad) == 0
        for key, prev_bias in before_biases.items():
            assert torch.equal(prev_bias, dict(model.named_buffers())[key])
        assert batch_out["skipped_step"] == 1.0
        assert batch_out["skipped_steps_total"] == float(step)

    _, finite_out, _, _ = runner.run_step(
        step=3,
        next_batch_fn=lambda: _make_distinct_microbatch(1),
        data_wait_seconds=0.0,
    )
    assert finite_out["skipped_step"] == 0.0
    assert finite_out["skipped_steps_total"] == 2.0
    assert any(not torch.equal(before_params[n], p) for n, p in model.named_parameters())


def test_step_runner_skips_non_finite_loss_and_preserves_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite loss (NaN/Inf) skips optimizer.step, clears grads, skips MoE bias update."""
    torch.manual_seed(42)
    model = _build_tiny_model(use_moe=True, num_layers=2, first_k_dense_layers=1)
    cfg = TrainConfig(
        precision="fp32",
        max_steps=10,
        grad_accum_steps=1,
        lr=1e-3,
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    runner = _make_runner(model, cfg)
    before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    before_biases = {
        k: v.detach().clone() for k, v in model.named_buffers() if "expert_bias" in k
    }
    orig_forward = model.forward

    for step, bad_val in ((1, float("nan")), (2, float("inf"))):
        def _bad_forward(*args: Any, _v: float = bad_val, **kwargs: Any) -> dict[str, Any]:
            out = orig_forward(*args, **kwargs)
            out["logits"] = out["logits"] * 0.0 + _v
            return out

        monkeypatch.setattr(model, "forward", _bad_forward)
        _, batch_out, _, _ = runner.run_step(
            step=step,
            next_batch_fn=lambda: _make_distinct_microbatch(1),
            data_wait_seconds=0.0,
        )
        for name, param in model.named_parameters():
            assert torch.equal(before_params[name], param), f"param {name} mutated on step {step}"
            assert param.grad is None or torch.count_nonzero(param.grad) == 0
        for key, prev_bias in before_biases.items():
            assert torch.equal(prev_bias, dict(model.named_buffers())[key])
        assert batch_out["skipped_step"] == 1.0
        assert batch_out["skipped_steps_total"] == float(step)

    monkeypatch.setattr(model, "forward", orig_forward)
    _, finite_out, _, _ = runner.run_step(
        step=3,
        next_batch_fn=lambda: _make_distinct_microbatch(1),
        data_wait_seconds=0.0,
    )
    assert finite_out["skipped_step"] == 0.0
    assert finite_out["skipped_steps_total"] == 2.0
    assert any(not torch.equal(before_params[n], p) for n, p in model.named_parameters())


def test_step_runner_scaler_enabled_skips_non_finite_loss_with_finite_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With GradScaler enabled, non-finite loss + finite grads skips step and backs off scale."""
    torch.manual_seed(7)
    model = _build_tiny_model(use_moe=False, num_layers=2, first_k_dense_layers=2)
    cfg = TrainConfig(
        precision="fp32", max_steps=4, grad_accum_steps=1, lr=1e-3, strict_grad_flow=False
    )
    runner = _make_runner(model, cfg)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    step_calls: list[int] = []
    update_scales: list[float | None] = []

    class _FakeScaler:
        def __init__(self) -> None:
            self._scale = 1024.0

        def is_enabled(self) -> bool:
            return True

        def unscale_(self, _opt: Any) -> None:
            pass

        def get_scale(self) -> float:
            return self._scale

        def get_backoff_factor(self) -> float:
            return 0.5

        def step(self, _opt: Any) -> None:
            step_calls.append(1)

        def update(self, new_scale: float | None = None) -> None:
            update_scales.append(new_scale)
            if new_scale is not None:
                self._scale = float(new_scale)

    runner.scaler = _FakeScaler()  # type: ignore[assignment]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    _, _, _, _, skipped = runner._optimizer_step(
        step=1, inspect_grads=False, loss_tensors=[torch.tensor(float("nan"))]
    )
    assert skipped is True
    assert step_calls == []
    assert update_scales == [512.0]
    for n, p in model.named_parameters():
        assert torch.equal(before[n], p)
        assert p.grad is None
