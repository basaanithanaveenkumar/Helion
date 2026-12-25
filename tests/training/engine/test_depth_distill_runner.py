"""Unit tests for DepthDistillRunner."""

import math

import torch

from helion.nn.models.llm.dory_looped_lm import DoryLoopedLM
from helion.training.engine.depth_distill_config import DepthDistillConfig
from helion.training.engine.depth_distill_runner import DepthDistillRunner


def _make_tiny_model() -> DoryLoopedLM:
    """Construct a tiny CPU DoryLoopedLM for fast runner tests."""
    return DoryLoopedLM(
        vocab_size=32,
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


def test_depth_distill_runner_step_updates_weights_and_teacher_no_grad() -> None:
    """run_step runs teacher under no_grad, updates weights, and returns expected metric keys."""
    torch.manual_seed(0)
    model = _make_tiny_model()
    grad_states: list[tuple[int | None, bool]] = []
    orig_forward = model.forward

    def _spy_forward(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> dict[str, object]:
        grad_states.append((num_loops, torch.is_grad_enabled()))
        return orig_forward(input_ids, attention_mask=attention_mask, num_loops=num_loops)

    model.forward = _spy_forward  # type: ignore[method-assign]
    cfg = DepthDistillConfig(student_loops=1, teacher_loops=3, precision="fp32", ce_weight=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    runner = DepthDistillRunner(cfg, model, optimizer, torch.device("cpu"))

    before = model.embedding.weight.detach().clone()
    batch = {"input_ids": torch.randint(0, 32, (2, 6))}
    metrics = runner.run_step(batch)

    assert grad_states == [(3, False), (1, True)]
    assert set(metrics.keys()) == {
        "loss",
        "distill_loss",
        "ce_loss",
        "moe_aux_loss",
        "learning_rate",
        "grad_norm",
        "student_loops",
        "teacher_loops",
        "loop/dead_grad_count",
        "loop/head_grad_norm",
        "loop/adapter_grad_norm",
        "loop/act_rms_max",
        "loop/state_delta_norm_max",
        "loop/is_blowing_up",
    }
    assert metrics["ce_loss"] == 0.0
    assert metrics["student_loops"] == 1.0
    assert metrics["teacher_loops"] == 3.0
    assert not torch.allclose(before, model.embedding.weight.detach())


def test_depth_distill_runner_with_ce_weight() -> None:
    """When ce_weight > 0, run_step computes positive ce_loss and combines it into total loss."""
    torch.manual_seed(0)
    model = _make_tiny_model()
    cfg = DepthDistillConfig(
        student_loops=1,
        teacher_loops=2,
        precision="fp32",
        distill_weight=1.0,
        ce_weight=0.5,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    runner = DepthDistillRunner(cfg, model, optimizer, torch.device("cpu"))

    batch = {
        "input_ids": torch.randint(0, 32, (2, 6)),
        "labels": torch.randint(0, 32, (2, 6)),
    }
    metrics = runner.run_step(batch)
    assert metrics["ce_loss"] > 0.0
    expected_total = metrics["distill_loss"] + 0.5 * metrics["ce_loss"]
    assert abs(metrics["loss"] - expected_total) < 1e-5


def test_depth_distill_runner_grad_accum_valid_tokens() -> None:
    """run_step handles a list of micro-batches with unequal loss_mask counts cleanly."""
    torch.manual_seed(0)
    model = _make_tiny_model()
    cfg = DepthDistillConfig(
        student_loops=1,
        teacher_loops=2,
        precision="fp32",
        ce_weight=0.0,
        grad_accum_steps=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    runner = DepthDistillRunner(cfg, model, optimizer, torch.device("cpu"))

    mask_a = torch.ones((2, 6), dtype=torch.float32)
    mask_a[1, -2:] = 0.0  # 10 valid tokens
    mask_b = torch.ones((2, 6), dtype=torch.float32)
    mask_b[:, -3:] = 0.0  # 6 valid tokens
    batches = [
        {"input_ids": torch.randint(0, 32, (2, 6)), "loss_mask": mask_a},
        {"input_ids": torch.randint(0, 32, (2, 6)), "loss_mask": mask_b},
    ]

    before = model.embedding.weight.detach().clone()
    metrics = runner.run_step(batches)

    assert math.isfinite(metrics["loss"]) and metrics["loss"] >= 0.0
    assert math.isfinite(metrics["distill_loss"]) and metrics["distill_loss"] >= 0.0
    assert math.isfinite(metrics["moe_aux_loss"]) and metrics["moe_aux_loss"] == 0.0
    assert not torch.allclose(before, model.embedding.weight.detach())


def test_depth_distill_runner_on_policy_generate() -> None:
    """on_policy_generate rolls out max_new_tokens and returns finite metrics."""
    torch.manual_seed(0)
    model = _make_tiny_model()
    cfg = DepthDistillConfig(
        student_loops=1,
        teacher_loops=2,
        precision="fp32",
        ce_weight=0.0,
        on_policy_generate=True,
        max_new_tokens=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    runner = DepthDistillRunner(cfg, model, optimizer, torch.device("cpu"))

    batch = {"input_ids": torch.randint(0, 32, (2, 4))}
    metrics = runner.run_step(batch)

    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["student_loops"] == 1.0
    assert metrics["teacher_loops"] == 2.0
