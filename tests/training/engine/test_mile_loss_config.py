"""Unit tests for MiLeLossConfig, TrainConfig.mile_loss, and scale_mtp_loss."""

import pytest

from helion.training.engine.mile_loss_config import MiLeLossConfig
from helion.training.engine.train_config import TrainConfig


def test_defaults_and_train_config_integration() -> None:
    """Requirement: Default values match spec and TrainConfig wires mile_loss & scale_mtp_loss."""
    cfg = MiLeLossConfig()
    assert cfg.enabled is False
    assert cfg.apply_to_ntp is True
    assert cfg.apply_to_mtp is False
    assert cfg.gamma == 1.0
    assert cfg.mtp_gamma is None
    assert cfg.detach_entropy is True
    assert cfg.normalize_weights is False
    assert cfg.chunk_size == 1024

    train_cfg = TrainConfig()
    assert train_cfg.mile_loss.enabled is False
    assert train_cfg.loop_depth_loss_weight.scale_mtp_loss is True


def test_helper_methods() -> None:
    """Requirement: is_ntp_enabled, is_mtp_enabled, and resolved_mtp_gamma behave as specified."""
    off = MiLeLossConfig(enabled=False, apply_to_ntp=True, apply_to_mtp=True, gamma=1.5)
    assert off.is_ntp_enabled() is False
    assert off.is_mtp_enabled() is False
    assert off.resolved_mtp_gamma() == 1.5

    ntp_only = MiLeLossConfig(enabled=True, apply_to_ntp=True, apply_to_mtp=False, gamma=1.25)
    assert ntp_only.is_ntp_enabled() is True
    assert ntp_only.is_mtp_enabled() is False
    assert ntp_only.resolved_mtp_gamma() == 1.25

    mtp_override = MiLeLossConfig(
        enabled=True, apply_to_ntp=False, apply_to_mtp=True, gamma=1.5, mtp_gamma=0.5
    )
    assert mtp_override.is_ntp_enabled() is False
    assert mtp_override.is_mtp_enabled() is True
    assert mtp_override.resolved_mtp_gamma() == 0.5


@pytest.mark.parametrize(
    "bad_val", [-0.1, -2.0, float("nan"), float("inf"), float("-inf"), True, False]
)
def test_rejects_invalid_gamma_and_mtp_gamma(bad_val: object) -> None:
    """Requirement: Negative, non-finite, or bool gamma/mtp_gamma raises ValueError."""
    with pytest.raises(ValueError):
        MiLeLossConfig(gamma=bad_val)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MiLeLossConfig(mtp_gamma=bad_val)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_chunk", [0, -1, -64, True, False])
def test_rejects_invalid_chunk_size(bad_chunk: object) -> None:
    """Requirement: chunk_size < 1 or bool raises ValueError."""
    with pytest.raises(ValueError):
        MiLeLossConfig(chunk_size=bad_chunk)  # type: ignore[arg-type]


def test_enabled_with_both_targets_disabled_raises() -> None:
    """Requirement: enabled=True with apply_to_ntp=False and apply_to_mtp=False raises."""
    with pytest.raises(ValueError):
        MiLeLossConfig(enabled=True, apply_to_ntp=False, apply_to_mtp=False)
