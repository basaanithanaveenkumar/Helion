"""Unit tests for DeepSeekMtpConfig (Section 10 blind spec verification)."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig
from helion.training.engine.train_config import TrainConfig

_REPO = Path(__file__).resolve().parents[3]
_BASE_7B_TRAIN = _REPO / "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml"


def test_chained_defaults_and_resolved_values() -> None:
    """Req 1: Default variant='chained' resolves num_offsets=5, ffn=4096, loop_counts=[1]*5."""
    cfg = DeepSeekMtpConfig()
    assert cfg.variant == "chained"
    assert cfg.num_offsets is None and cfg.resolved_num_offsets() == 5
    assert cfg.ffn_hidden_dim is None and cfg.resolved_ffn_hidden_dim() == 4096
    assert cfg.loop_counts is None and cfg.resolved_loop_counts() == [1, 1, 1, 1, 1]
    assert cfg.loss_coeff == pytest.approx(0.3)
    assert cfg.use_qk_norm is True
    assert cfg.norm_eps == pytest.approx(1e-6)
    assert cfg.dropout == pytest.approx(0.0)
    assert cfg.use_bias is False
    assert cfg.use_fused_projections is True


def test_looped_defaults_and_explicit_overrides() -> None:
    """Req 1: variant='looped' resolves (4, 8192, [2,3,4,5]) and explicit overrides work."""
    looped = DeepSeekMtpConfig(variant="looped")
    assert looped.resolved_num_offsets() == 4
    assert looped.resolved_ffn_hidden_dim() == 8192
    assert looped.resolved_loop_counts() == [2, 3, 4, 5]

    custom = DeepSeekMtpConfig(
        variant="looped",
        num_offsets=3,
        ffn_hidden_dim=2048,
        loop_counts=[2, 4, 6],
    )
    assert custom.resolved_num_offsets() == 3
    assert custom.resolved_ffn_hidden_dim() == 2048
    assert custom.resolved_loop_counts() == [2, 4, 6]


def test_rejects_unknown_fields_mutation_and_bad_variant() -> None:
    """Req 1: StrictModel rejects extra fields, frozen mutation, and invalid variant."""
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
    ],
)
def test_validation_rejects_invalid_numeric_and_list_fields(kwargs: dict[str, object]) -> None:
    """Req 1: Rejects bool/<1 ints, wrong loop_counts len, non-finite/bad floats, bad dropout."""
    with pytest.raises(ValidationError):
        DeepSeekMtpConfig(**kwargs)  # type: ignore[arg-type]


def test_train_config_mtp_defaults_to_none_and_base_7b_yaml_has_none() -> None:
    """Req 1: TrainConfig().mtp is None and base 7B training YAML loads with mtp=None."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    assert TrainConfig().mtp is None
    raw = RecipeRunner().load_recipe(str(_BASE_7B_TRAIN))
    base_cfg = TrainConfig(**raw["training"])
    assert base_cfg.mtp is None
