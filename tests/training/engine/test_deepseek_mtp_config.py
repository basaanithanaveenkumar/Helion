"""Unit tests for DeepSeekMtpConfig (Section 10 blind spec verification)."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig
from helion.training.engine.train_config import TrainConfig

_REPO = Path(__file__).resolve().parents[3]
_BASE_7B_TRAIN = _REPO / "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml"


def test_default_variant_is_elr_looped() -> None:
    """Default DeepSeekMtpConfig() uses variant='elr_looped' and expected defaults."""
    cfg = DeepSeekMtpConfig()
    assert cfg.variant == "elr_looped"
    assert cfg.is_shared_weights() is True
    assert cfg.uses_elr() is True
    assert cfg.resolved_num_offsets() == 4
    assert cfg.resolved_ffn_hidden_dim() == 8192
    assert cfg.resolved_num_layers_per_stage() == 2
    assert cfg.resolved_loop_counts() == [2, 3, 4, 5]
    assert cfg.loss_coeff == pytest.approx(0.3)
    assert cfg.use_qk_norm is True
    assert cfg.norm_eps == pytest.approx(1e-6)
    assert cfg.dropout == pytest.approx(0.0)
    assert cfg.use_bias is False
    assert cfg.use_fused_projections is True


@pytest.mark.parametrize(
    ("variant", "shared", "elr", "offsets", "layers", "loop_counts"),
    [
        ("chained", False, False, 5, 1, [1, 1, 1, 1, 1]),
        ("looped", True, False, 4, 2, [2, 3, 4, 5]),
        ("elr_looped", True, True, 4, 2, [2, 3, 4, 5]),
        ("elr_chained", False, True, 5, 1, [1, 1, 1, 1, 1]),
    ],
)
def test_all_four_variants_helpers_and_resolved_defaults(
    variant: str,
    shared: bool,
    elr: bool,
    offsets: int,
    layers: int,
    loop_counts: list[int],
) -> None:
    """All 4 variants resolve shared/ELR flags, ffn_hidden_dim=8192, offsets, layers, loops."""
    cfg = DeepSeekMtpConfig(variant=variant)  # type: ignore[arg-type]
    assert cfg.is_shared_weights() is shared
    assert cfg.uses_elr() is elr
    assert cfg.resolved_ffn_hidden_dim() == 8192
    assert cfg.resolved_num_offsets() == offsets
    assert cfg.resolved_num_layers_per_stage() == layers
    assert cfg.resolved_loop_counts() == loop_counts


def test_explicit_overrides_honored() -> None:
    """Explicit overrides for ffn_hidden_dim, num_layers_per_stage, num_offsets, loop_counts."""
    custom = DeepSeekMtpConfig(
        variant="elr_looped",
        num_offsets=3,
        ffn_hidden_dim=4096,
        num_layers_per_stage=3,
        loop_counts=[2, 4, 6],
    )
    assert custom.resolved_num_offsets() == 3
    assert custom.resolved_ffn_hidden_dim() == 4096
    assert custom.resolved_num_layers_per_stage() == 3
    assert custom.resolved_loop_counts() == [2, 4, 6]


def test_rejects_unknown_fields_mutation_and_bad_variant() -> None:
    """StrictModel rejects extra fields, frozen mutation, and invalid variant."""
    with pytest.raises(ValidationError):
        DeepSeekMtpConfig(unknown_key=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        DeepSeekMtpConfig(variant="invalid")  # type: ignore[arg-type]

    cfg = DeepSeekMtpConfig()
    with pytest.raises(ValidationError):
        cfg.loss_coeff = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_offsets": 0},
        {"num_offsets": True},
        {"ffn_hidden_dim": 0},
        {"ffn_hidden_dim": False},
        {"num_layers_per_stage": 0},
        {"num_layers_per_stage": -1},
        {"num_layers_per_stage": True},
        {"d_cond": 0},
        {"d_cond": False},
        {"low_rank": 0},
        {"low_rank": True},
        {"num_offsets": 3, "loop_counts": [1, 1]},
        {"num_offsets": 2, "loop_counts": [1, 0]},
        {"num_offsets": 2, "loop_counts": [True, 2]},
        {"loss_coeff": -0.1},
        {"loss_coeff": math.nan},
        {"loss_coeff": math.inf},
        {"norm_eps": 0.0},
        {"norm_eps": math.nan},
        {"norm_eps": math.inf},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"loop1_scale": 0.0},
        {"loop1_scale": -1.0},
        {"loop1_scale": math.nan},
        {"loop1_scale": math.inf},
    ],
)
def test_validation_rejects_invalid_numeric_and_list_fields(kwargs: dict[str, object]) -> None:
    """Rejects bool/<1 ints, wrong loop_counts len, non-finite/bad floats, bad dropout."""
    with pytest.raises(ValidationError):
        DeepSeekMtpConfig(**kwargs)  # type: ignore[arg-type]


def test_train_config_mtp_defaults_to_none_and_base_7b_yaml_has_none() -> None:
    """TrainConfig().mtp is None and base 7B training YAML loads with mtp=None."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    assert TrainConfig().mtp is None
    raw = RecipeRunner().load_recipe(str(_BASE_7B_TRAIN))
    base_cfg = TrainConfig(**raw["training"])
    assert base_cfg.mtp is None


def test_elr_looped_moe_defaults_and_helpers() -> None:
    """Spec 2.6: elr_looped_moe resolves all default ELR, offset, and MoE settings."""
    cfg = DeepSeekMtpConfig(variant="elr_looped_moe")
    assert cfg.is_shared_weights() is True
    assert cfg.uses_elr() is True
    assert cfg.uses_moe() is True
    assert cfg.resolved_offset_dim() == 512
    assert cfg.offset_emb_dim == 128
    assert cfg.resolved_num_routed_experts() == 8
    assert cfg.resolved_num_shared_experts() == 1
    assert cfg.resolved_top_k() == 2
    assert cfg.resolved_expert_hidden_dim() == 1024
    assert cfg.resolved_num_offsets() == 4
    assert cfg.resolved_num_layers_per_stage() == 2
    assert cfg.resolved_loop_counts() == [2, 3, 4, 5]

    non_moe = DeepSeekMtpConfig(variant="elr_looped")
    assert non_moe.uses_moe() is False
    assert non_moe.resolved_offset_dim() == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offset_dim": -1},
        {"offset_dim": True},
        {"offset_emb_dim": 0},
        {"offset_emb_dim": -4},
        {"offset_emb_dim": 15},
        {"offset_emb_dim": False},
        {"num_routed_experts": 0},
        {"num_routed_experts": True},
        {"num_shared_experts": -1},
        {"num_shared_experts": False},
        {"top_k": 0},
        {"top_k": 9},
        {"num_routed_experts": 4, "top_k": 5},
        {"top_k": True},
        {"expert_hidden_dim": 0},
        {"expert_hidden_dim": False},
    ],
)
def test_elr_looped_moe_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    """Spec 2.6: rejects bools, negative offset_dim, odd/<=0 offset_emb_dim, bad MoE args."""
    with pytest.raises(ValidationError):
        DeepSeekMtpConfig(variant="elr_looped_moe", **kwargs)  # type: ignore[arg-type]
