"""Orchestrator enforcing the 5-stage convergent frontier post-training recipe."""

import math
from typing import Any

from loguru import logger

from helion.rl.config.scale_rl_config import ScaleRlConfig


class FrontierStageOrchestrator:
    """Validates exact stage order, checkpoint handoffs, and per-stage KL guards."""

    def __init__(self, config: ScaleRlConfig | None = None) -> None:
        """Initialize stage progression state from validated ScaleRlConfig."""
        self.config = config if config is not None else ScaleRlConfig()
        self._completed: list[str] = []
        self._active_stage: str | None = None
        self._active_kl_coeff: float | None = None
        self._manifests: dict[str, dict[str, Any]] = {}

    def _validate_kl_policy(self, stage: str, kl_coeff: float | None) -> None:
        if kl_coeff is None:
            return
        if isinstance(kl_coeff, bool) or not math.isfinite(float(kl_coeff)):
            raise ValueError(f"kl_coeff for stage '{stage}' must be a finite float.")
        kl_value = float(kl_coeff)
        if kl_value < 0.0:
            raise ValueError(f"kl_coeff for stage '{stage}' must be >= 0.0, got {kl_value}.")
        if stage == "online_rlvr" and kl_value > self.config.rlvr_max_kl_coeff:
            raise ValueError(
                f"online_rlvr kl_coeff ({kl_value}) exceeds rlvr_max_kl_coeff "
                f"({self.config.rlvr_max_kl_coeff})."
            )

    def _validate_handoff_manifest(
        self, stage: str, next_index: int, input_manifest: dict[str, Any] | None
    ) -> None:
        if next_index == 0:
            return
        prev_stage = self.config.stages[next_index - 1]
        if input_manifest is None:
            raise ValueError(
                f"Stage '{stage}' requires an input_manifest from previous stage '{prev_stage}'."
            )
        if input_manifest.get("stage") != prev_stage:
            raise ValueError(
                f"Stage '{stage}' expected handoff from '{prev_stage}', "
                f"got '{input_manifest.get('stage')}'."
            )
        if not input_manifest.get("output_checkpoint"):
            raise ValueError(
                f"Stage '{stage}' input_manifest from '{prev_stage}' is missing output_checkpoint."
            )
        recorded = self._manifests.get(prev_stage, {}).get("output_checkpoint")
        if recorded is not None and input_manifest["output_checkpoint"] != recorded:
            raise ValueError(
                f"Stage '{stage}' handoff checkpoint '{input_manifest['output_checkpoint']}' "
                f"does not match recorded '{prev_stage}' checkpoint '{recorded}'."
            )

    def begin_stage(
        self,
        stage: str,
        input_manifest: dict[str, Any] | None = None,
        kl_coeff: float | None = None,
    ) -> dict[str, Any]:
        """Validate stage order, handoff manifest, and KL policy before entering a stage."""
        if self._active_stage is not None:
            raise ValueError(
                f"Cannot begin '{stage}' while stage '{self._active_stage}' is still active."
            )
        next_index = len(self._completed)
        if next_index >= len(self.config.stages):
            raise ValueError("All frontier post-training stages are already complete.")
        expected_stage = self.config.stages[next_index]
        if stage not in self.config.stages:
            raise ValueError(f"Unknown stage '{stage}'. Valid stages: {self.config.stages}.")
        if stage != expected_stage:
            raise ValueError(
                f"Out-of-order stage transition: expected '{expected_stage}', got '{stage}'."
            )
        self._validate_handoff_manifest(stage, next_index, input_manifest)
        self._validate_kl_policy(stage, kl_coeff)
        self._active_stage = stage
        self._active_kl_coeff = float(kl_coeff) if kl_coeff is not None else None
        logger.info("Beginning frontier stage {}/{}: '{}'",
                    next_index + 1, len(self.config.stages), stage)
        return {
            "stage": stage,
            "stage_index": next_index,
            "kl_coeff": self._active_kl_coeff,
            "kl_anchor_target": (
                self.config.alignment_kl_beta if stage == "hybrid_alignment" else None
            ),
        }

    def complete_stage(
        self,
        stage: str,
        output_checkpoint: str,
        metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Record stage completion and return its checkpoint handoff manifest."""
        if self._active_stage != stage:
            raise ValueError(
                f"Cannot complete stage '{stage}'; active stage is '{self._active_stage}'."
            )
        if not isinstance(output_checkpoint, str) or not output_checkpoint.strip():
            raise ValueError("output_checkpoint must be a non-empty string.")
        stage_index = len(self._completed)
        manifest: dict[str, Any] = {
            "stage": stage,
            "stage_index": stage_index,
            "output_checkpoint": output_checkpoint,
            "kl_coeff": self._active_kl_coeff,
            "kl_anchor_target": (
                self.config.alignment_kl_beta if stage == "hybrid_alignment" else None
            ),
            "metrics": dict(metrics) if metrics is not None else {},
        }
        self._completed.append(stage)
        self._manifests[stage] = manifest
        self._active_stage = None
        self._active_kl_coeff = None
        logger.info("Completed frontier stage '{}': checkpoint={}", stage, output_checkpoint)
        return manifest

    @property
    def is_complete(self) -> bool:
        """Return True once all configured frontier stages have completed."""
        return len(self._completed) == len(self.config.stages)

    def status(self) -> dict[str, Any]:
        """Return a snapshot of stage progression and recorded handoff manifests."""
        next_index = len(self._completed)
        next_stage = (
            self.config.stages[next_index]
            if next_index < len(self.config.stages)
            else None
        )
        return {
            "active_stage": self._active_stage,
            "completed_stages": list(self._completed),
            "next_stage": next_stage,
            "is_complete": self.is_complete,
            "manifests": dict(self._manifests),
        }
