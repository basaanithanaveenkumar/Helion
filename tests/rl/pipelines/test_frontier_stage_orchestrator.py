"""Unit tests for FrontierStageOrchestrator."""

from __future__ import annotations

import math

import pytest

from helion.rl.config.scale_rl_config import ScaleRlConfig
from helion.rl.pipelines.frontier_stage_orchestrator import FrontierStageOrchestrator


def test_frontier_stage_orchestrator_full_five_stage_lifecycle() -> None:
    """Executes all 5 stages in exact order with manifest handoffs and status progression."""
    cfg = ScaleRlConfig()
    orch = FrontierStageOrchestrator(cfg)

    assert not orch.is_complete
    initial_status = orch.status()
    assert initial_status["completed_stages"] == []
    assert initial_status["active_stage"] is None

    prev_manifest: dict[str, object] | None = None
    for idx, stage in enumerate(cfg.stages):
        kl = 0.005 if stage == "online_rlvr" else 0.03
        begin_info = orch.begin_stage(
            stage,
            input_manifest=prev_manifest,
            kl_coeff=kl,
        )
        assert orch.status()["active_stage"] == stage
        if stage == "hybrid_alignment":
            assert begin_info["kl_anchor_target"] == cfg.alignment_kl_beta

        manifest = orch.complete_stage(
            stage,
            output_checkpoint=f"checkpoints/{stage}/step_100.pt",
            metrics={"pass_rate": 0.2 + 0.1 * idx},
        )
        assert manifest["stage"] == stage
        assert manifest["output_checkpoint"] == f"checkpoints/{stage}/step_100.pt"
        if stage == "hybrid_alignment":
            assert manifest["kl_anchor_target"] == cfg.alignment_kl_beta

        prev_manifest = manifest
        status = orch.status()
        assert status["active_stage"] is None
        assert len(status["completed_stages"]) == idx + 1

    assert orch.is_complete


def test_frontier_stage_orchestrator_rejects_out_of_order_and_unknown_stages() -> None:
    """Out-of-order or unknown stages raise ValueError."""
    orch = FrontierStageOrchestrator(ScaleRlConfig())

    with pytest.raises(ValueError):
        orch.begin_stage("online_rlvr")

    with pytest.raises(ValueError):
        orch.begin_stage("nonexistent_stage")


def test_frontier_stage_orchestrator_rejects_active_stage_and_wrong_completion() -> None:
    """Starting a stage while active or completing wrong/inactive stage raises ValueError."""
    orch = FrontierStageOrchestrator(ScaleRlConfig())

    with pytest.raises(ValueError):
        orch.complete_stage("cold_start_sft", output_checkpoint="ckpt/sft.pt")

    orch.begin_stage("cold_start_sft")

    with pytest.raises(ValueError):
        orch.begin_stage("online_rlvr")

    with pytest.raises(ValueError):
        orch.complete_stage("online_rlvr", output_checkpoint="ckpt/rlvr.pt")

    with pytest.raises(ValueError):
        orch.complete_stage("cold_start_sft", output_checkpoint="")

    with pytest.raises(ValueError):
        orch.complete_stage("cold_start_sft", output_checkpoint="   ")


def test_frontier_stage_orchestrator_manifest_handoff_guards() -> None:
    """Stages after stage 0 require a matching input_manifest with output_checkpoint."""
    orch = FrontierStageOrchestrator(ScaleRlConfig())
    orch.begin_stage("cold_start_sft")
    sft_manifest = orch.complete_stage("cold_start_sft", output_checkpoint="ckpt/sft.pt")

    # Missing input_manifest
    with pytest.raises(ValueError):
        orch.begin_stage("online_rlvr", input_manifest=None, kl_coeff=0.005)

    # Mismatched stage in input_manifest
    with pytest.raises(ValueError):
        orch.begin_stage(
            "online_rlvr",
            input_manifest={"stage": "wrong_stage", "output_checkpoint": "ckpt/sft.pt"},
            kl_coeff=0.005,
        )

    # Mismatched output_checkpoint in input_manifest
    with pytest.raises(ValueError):
        orch.begin_stage(
            "online_rlvr",
            input_manifest={"stage": "cold_start_sft", "output_checkpoint": "ckpt/other.pt"},
            kl_coeff=0.005,
        )

    # Missing output_checkpoint key in input_manifest
    with pytest.raises(ValueError):
        orch.begin_stage(
            "online_rlvr",
            input_manifest={"stage": "cold_start_sft"},
            kl_coeff=0.005,
        )

    # Valid handoff succeeds
    orch.begin_stage("online_rlvr", input_manifest=sft_manifest, kl_coeff=0.005)


def test_frontier_stage_orchestrator_rejects_entering_stage_after_completion() -> None:
    """Entering any stage after all stages are complete raises ValueError."""
    cfg = ScaleRlConfig(stages=("cold_start_sft", "online_rlvr"))
    orch = FrontierStageOrchestrator(cfg)

    orch.begin_stage("cold_start_sft")
    m0 = orch.complete_stage("cold_start_sft", output_checkpoint="ckpt/sft.pt")
    orch.begin_stage("online_rlvr", input_manifest=m0, kl_coeff=0.005)
    m1 = orch.complete_stage("online_rlvr", output_checkpoint="ckpt/rlvr.pt")

    assert orch.is_complete
    with pytest.raises(ValueError):
        orch.begin_stage("cold_start_sft", input_manifest=m1)


@pytest.mark.parametrize("bad_kl", [-0.01, True, False, math.nan, math.inf, -math.inf])
def test_frontier_stage_orchestrator_rejects_invalid_kl_coeff(bad_kl: object) -> None:
    """All stages reject negative, boolean, or non-finite kl_coeff."""
    orch = FrontierStageOrchestrator(ScaleRlConfig())
    with pytest.raises(ValueError):
        orch.begin_stage("cold_start_sft", kl_coeff=bad_kl)  # type: ignore[arg-type]


def test_frontier_stage_orchestrator_online_rlvr_kl_cap() -> None:
    """online_rlvr rejects kl_coeff > rlvr_max_kl_coeff."""
    cfg = ScaleRlConfig(rlvr_max_kl_coeff=0.01)
    orch = FrontierStageOrchestrator(cfg)
    orch.begin_stage("cold_start_sft")
    m0 = orch.complete_stage("cold_start_sft", output_checkpoint="ckpt/sft.pt")

    with pytest.raises(ValueError):
        orch.begin_stage("online_rlvr", input_manifest=m0, kl_coeff=0.02)

    # Boundary value == rlvr_max_kl_coeff is allowed
    orch.begin_stage("online_rlvr", input_manifest=m0, kl_coeff=0.01)
