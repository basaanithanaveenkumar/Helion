"""Configuration model for opt-in TorchTitan-style FP8 + regional compile + FSDP2 training."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TorchTitanFp8Config(BaseModel):
    """Settings for dynamic ``torchao`` FP8, regional ``torch.compile``, and looped ``FSDP2``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    fp8_recipe: Literal["rowwise", "rowwise_with_gw_hp", "mxfp8", "tensorwise"] = "rowwise"
    regional_compile: bool = True
    use_fsdp2: bool = False
    core_reshard_after_forward: bool = False
    non_core_reshard_after_forward: bool = True
    skip_module_patterns: list[str] = Field(
        default_factory=lambda: [
            "embed",
            "lm_head",
            "norm",
            "loop_conditioner",
            "entry_modulation",
            "adaptive_delta",
            "elr_modulator",
            "attn_cond",
            "ffn_cond",
            "router",
            "output_gate",
        ]
    )
    pipeline_parallel_degree: int = Field(default=1, ge=1, le=1)
    debug_steps: int = Field(default=20, ge=0)
    watchdog_weight_interval: int = Field(default=500, ge=0)
    fail_on_non_finite: bool = False
