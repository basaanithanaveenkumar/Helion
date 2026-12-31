"""Integration tests for StepRunner MiLe Loss (NTP/MTP) and dynamic-k scaling."""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

from helion.core.nodes.recipe_runner import RecipeRunner
from helion.losses.objectives.mile_loss import MiLeLoss
from helion.training.engine.loop_depth_loss_weight_config import LoopDepthLossWeightConfig
from helion.training.engine.mile_loss_config import MiLeLossConfig
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.adam_w_builder import AdamWBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine


class _TinyLoopedMtpModel(nn.Module):
    """Tiny stub looped model returning logits and optional mtp_hidden_states."""

    max_loops: int = 8

    def __init__(self, vocab_size: int = 24, dim: int = 12, with_mtp: bool = False) -> None:
        super().__init__()
        self.with_mtp = with_mtp
        self.embed = nn.Embedding(vocab_size, dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if with_mtp:
            self.mtp_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del num_loops, kwargs
        hidden = self.embed(input_ids)
        out: dict[str, Any] = {"logits": self.lm_head(hidden)}
        if self.with_mtp:
            out["mtp_hidden_states"] = {2: self.mtp_proj(hidden)}
        return out


def _make_batch(seed: int = 100) -> dict[str, torch.Tensor]:
    """Build a deterministic (2, 8) microbatch."""
    gen = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(0, 24, (2, 8), generator=gen, dtype=torch.long),
        "labels": torch.randint(0, 24, (2, 8), generator=gen, dtype=torch.long),
        "loss_mask": torch.ones((2, 8), dtype=torch.float32),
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


@pytest.mark.parametrize("with_mtp", [False, True])
def test_disabled_is_bit_exact_and_omits_mile_keys(with_mtp: bool) -> None:
    """Requirement: mile_loss.enabled=False is bit-exact vs default and omits MiLe keys."""
    torch.manual_seed(7)
    m_def = _TinyLoopedMtpModel(with_mtp=with_mtp)
    m_off = _TinyLoopedMtpModel(with_mtp=with_mtp)
    m_off.load_state_dict(m_def.state_dict())

    cfg_def = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fused_linear_ce=False,
        mtp_loss_coeff=0.3 if with_mtp else 0.0,
        fixed_num_loops=4,
    )
    cfg_off = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fused_linear_ce=False,
        mtp_loss_coeff=0.3 if with_mtp else 0.0,
        fixed_num_loops=4,
        mile_loss=MiLeLossConfig(enabled=False),
    )
    loss_def, out_def, _, _ = _make_runner(m_def, cfg_def).run_step(
        step=1, next_batch_fn=lambda: _make_batch(10), data_wait_seconds=0.0
    )
    loss_off, out_off, _, _ = _make_runner(m_off, cfg_off).run_step(
        step=1, next_batch_fn=lambda: _make_batch(10), data_wait_seconds=0.0
    )

    assert loss_def == loss_off
    for key in ("main_loss", "z_loss", "grad_norm"):
        assert out_def[key] == out_off[key]
    for mile_key in ("mile_loss", "mile_entropy_mean", "mile_weight_mean"):
        assert mile_key not in out_off
    for p1, p2 in zip(m_def.parameters(), m_off.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_mile_ntp_only_mtp_only_and_both() -> None:
    """Requirement: NTP-only, MTP-only, and both modes match MiLe while CE metrics stay CE."""
    torch.manual_seed(17)
    base_model = _TinyLoopedMtpModel(with_mtp=True)
    batch = _make_batch(21)

    def _run(mile_cfg: MiLeLossConfig) -> tuple[float, dict[str, Any]]:
        model = _TinyLoopedMtpModel(with_mtp=True)
        model.load_state_dict(base_model.state_dict())
        cfg = TrainConfig(
            precision="fp32",
            max_steps=4,
            grad_accum_steps=1,
            fused_linear_ce=False,
            z_loss_coeff=0.0,
            mtp_loss_coeff=0.5,
            fixed_num_loops=1,
            mile_loss=mile_cfg,
        )
        loss, out, _, _ = _make_runner(model, cfg).run_step(
            step=1, next_batch_fn=lambda: batch, data_wait_seconds=0.0
        )
        return loss, out

    loss_ce, out_ce = _run(MiLeLossConfig(enabled=False))
    loss_ntp, out_ntp = _run(
        MiLeLossConfig(enabled=True, apply_to_ntp=True, apply_to_mtp=False, gamma=1.0)
    )
    loss_mtp, out_mtp = _run(
        MiLeLossConfig(enabled=True, apply_to_ntp=False, apply_to_mtp=True, gamma=1.0)
    )
    loss_both, out_both = _run(
        MiLeLossConfig(
            enabled=True, apply_to_ntp=True, apply_to_mtp=True, gamma=1.0, mtp_gamma=0.5
        )
    )

    # Exact NTP MiLe reference on the initial weights.
    with torch.no_grad():
        ntp_logits = base_model(batch["input_ids"])["logits"]
        expected_ntp_mile = MiLeLoss(gamma=1.0, chunk_size=0)(
            ntp_logits, batch["labels"], loss_mask=batch["loss_mask"]
        )["loss"].item()

    # Main CE loss, per_token_loss, and mtp_per_offset_loss stay unscaled CE in all modes.
    for out_x in (out_ntp, out_mtp, out_both):
        assert out_x["main_loss"] == pytest.approx(out_ce["main_loss"], rel=1e-6)
        assert torch.allclose(out_x["per_token_loss"], out_ce["per_token_loss"], atol=1e-6)
        assert out_x["mtp_per_offset_loss"] is not None
        assert out_ce["mtp_per_offset_loss"] is not None
        assert out_x["mtp_per_offset_loss"][2] == pytest.approx(
            out_ce["mtp_per_offset_loss"][2], rel=1e-6
        )

    # NTP-only: total loss = expected_ntp_mile + 0.5 * mtp_ce.
    mtp_ce = out_ce["mtp_per_offset_loss"][2]
    assert loss_ntp == pytest.approx(expected_ntp_mile + 0.5 * mtp_ce, rel=1e-5)
    assert out_ntp["mile_loss"] == pytest.approx(expected_ntp_mile, rel=1e-5)

    # MTP-only: optimization loss exceeds pure CE, and differs from NTP-only.
    assert loss_mtp > loss_ce
    assert loss_both > loss_ntp
    assert out_both["grad_norm"] != pytest.approx(out_ce["grad_norm"], rel=1e-4)


@pytest.mark.parametrize("use_mile", [False, True])
def test_dynamic_k_scales_both_ntp_and_mtp_for_ce_and_mile(use_mile: bool) -> None:
    """Requirement: Dynamic k scales both NTP and MTP by w(k) for CE and MiLe."""
    torch.manual_seed(29)
    base_model = _TinyLoopedMtpModel(with_mtp=True)
    batch = _make_batch(31)
    mile_cfg = (
        MiLeLossConfig(enabled=True, apply_to_ntp=True, apply_to_mtp=True, gamma=1.0)
        if use_mile
        else MiLeLossConfig(enabled=False)
    )
    ldw = LoopDepthLossWeightConfig(
        enabled=True, mode="proportional", scale_aux_losses=False, scale_mtp_loss=True
    )

    losses: dict[int, float] = {}
    grads: dict[int, float] = {}
    for k in (1, 4, 8):
        model = _TinyLoopedMtpModel(with_mtp=True)
        model.load_state_dict(base_model.state_dict())
        cfg = TrainConfig(
            precision="fp32",
            max_steps=4,
            grad_accum_steps=1,
            fused_linear_ce=False,
            z_loss_coeff=0.0,
            mtp_loss_coeff=0.4,
            fixed_num_loops=k,
            mile_loss=mile_cfg,
            loop_depth_loss_weight=ldw,
        )
        loss, out, _, _ = _make_runner(model, cfg).run_step(
            step=1, next_batch_fn=lambda: batch, data_wait_seconds=0.0
        )
        losses[k] = loss
        grads[k] = out["grad_norm"]

    assert losses[4] / losses[1] == pytest.approx(1.4, rel=1e-5)
    assert losses[8] / losses[1] == pytest.approx(1.8, rel=1e-5)
    assert grads[4] / grads[1] == pytest.approx(1.4, rel=1e-5)
    assert grads[8] / grads[1] == pytest.approx(1.8, rel=1e-5)


def test_dynamic_k_scale_aux_losses_never_double_scales_mtp() -> None:
    """Requirement: scale_aux_losses=True scales MTP once (never double-scaled) and scales z."""
    torch.manual_seed(43)
    base_model = _TinyLoopedMtpModel(with_mtp=True)
    batch = _make_batch(47)

    def _run(scale_aux: bool, scale_mtp: bool) -> tuple[float, dict[str, Any]]:
        model = _TinyLoopedMtpModel(with_mtp=True)
        model.load_state_dict(base_model.state_dict())
        cfg = TrainConfig(
            precision="fp32",
            max_steps=4,
            grad_accum_steps=1,
            fused_linear_ce=False,
            z_loss_coeff=0.1,
            mtp_loss_coeff=0.5,
            fixed_num_loops=4,
            loop_depth_loss_weight=LoopDepthLossWeightConfig(
                enabled=True,
                mode="proportional",
                scale_aux_losses=scale_aux,
                scale_mtp_loss=scale_mtp,
            ),
        )
        loss, out, _, _ = _make_runner(model, cfg).run_step(
            step=1, next_batch_fn=lambda: batch, data_wait_seconds=0.0
        )
        return loss, out

    loss_aux_f, out_aux_f = _run(scale_aux=False, scale_mtp=True)
    loss_aux_t, out_aux_t = _run(scale_aux=True, scale_mtp=True)
    loss_no_mtp, out_no_mtp = _run(scale_aux=False, scale_mtp=False)
    loss_aux_no_mtp, out_aux_no_mtp = _run(scale_aux=True, scale_mtp=False)

    ntp_ce = out_aux_f["main_loss"]
    z_loss = out_aux_f["z_loss"]
    mtp_term = 0.5 * out_aux_f["mtp_per_offset_loss"][2]

    # scale_aux=False, scale_mtp=True: (ntp + mtp) * 1.4 + z_loss
    assert loss_aux_f == pytest.approx((ntp_ce + mtp_term) * 1.4 + z_loss, rel=1e-5)
    # scale_aux=True, scale_mtp=True: (ntp + mtp + z_loss) * 1.4 (MTP scaled once, NOT 1.4^2)
    assert loss_aux_t == pytest.approx((ntp_ce + mtp_term + z_loss) * 1.4, rel=1e-5)
    # scale_aux=False, scale_mtp=False: ntp * 1.4 + mtp * 1.0 + z_loss
    assert loss_no_mtp == pytest.approx(ntp_ce * 1.4 + mtp_term + out_no_mtp["z_loss"], rel=1e-5)
    # scale_aux=True, scale_mtp=False: (ntp + z_loss) * 1.4 + mtp * 1.0 (MTP stays unscaled)
    assert loss_aux_no_mtp == pytest.approx(
        (ntp_ce + out_aux_no_mtp["z_loss"]) * 1.4 + mtp_term, rel=1e-5
    )


def test_bidirectional_checkpoint_roundtrip() -> None:
    """Requirement: state_dict keys identical and strict=True loads cleanly both ways."""
    torch.manual_seed(61)
    m_ce = _TinyLoopedMtpModel(with_mtp=True)
    m_mile = _TinyLoopedMtpModel(with_mtp=True)
    m_mile.load_state_dict(m_ce.state_dict())

    cfg_ce = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fused_linear_ce=False,
        mtp_loss_coeff=0.3,
        mile_loss=MiLeLossConfig(enabled=False),
    )
    cfg_mile = TrainConfig(
        precision="fp32",
        max_steps=4,
        grad_accum_steps=1,
        fused_linear_ce=False,
        mtp_loss_coeff=0.3,
        mile_loss=MiLeLossConfig(enabled=True, apply_to_ntp=True, apply_to_mtp=True),
    )
    _make_runner(m_ce, cfg_ce).run_step(
        step=1, next_batch_fn=lambda: _make_batch(70), data_wait_seconds=0.0
    )
    _make_runner(m_mile, cfg_mile).run_step(
        step=1, next_batch_fn=lambda: _make_batch(70), data_wait_seconds=0.0
    )

    assert set(m_ce.state_dict().keys()) == set(m_mile.state_dict().keys())
    m_ce.load_state_dict(m_mile.state_dict(), strict=True)
    m_mile.load_state_dict(m_ce.state_dict(), strict=True)
    _make_runner(m_ce, cfg_ce).run_step(
        step=2, next_batch_fn=lambda: _make_batch(71), data_wait_seconds=0.0
    )
    _make_runner(m_mile, cfg_mile).run_step(
        step=2, next_batch_fn=lambda: _make_batch(71), data_wait_seconds=0.0
    )


def test_pretrain_recipes_and_metrics_yaml_defaults() -> None:
    """Requirement: Pretrain recipes default mile_loss=off, scale_mtp_loss=True, metric active."""
    runner = RecipeRunner()
    dense_path = Path("configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml")
    mtp_paths = sorted(Path("configs/training/pretrain/helion_7b_mtp").glob("*.yaml"))
    assert len(mtp_paths) == 4

    for path in [dense_path, *mtp_paths]:
        recipe = runner.load_recipe(path)
        training = recipe["training"]
        mile_cfg = MiLeLossConfig.model_validate(training.get("mile_loss", {}))
        ldw_cfg = LoopDepthLossWeightConfig.model_validate(
            training.get("loop_depth_loss_weight", {})
        )
        assert mile_cfg.enabled is False, f"{path} must default mile_loss.enabled=False"
        assert ldw_cfg.scale_mtp_loss is True, f"{path} must default scale_mtp_loss=True"

    raw = yaml.safe_load(Path("configs/metrics/pretrain.yaml").read_text(encoding="utf-8"))
    by_type = {entry["type"]: entry for entry in raw["metrics"]}
    assert "mile_loss" in by_type
    entry = by_type["mile_loss"]
    assert entry["log_console"] is True
    assert entry["log_tensorboard"] is True
    assert entry["every_n_steps"] == 25
