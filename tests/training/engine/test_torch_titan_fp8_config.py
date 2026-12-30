"""Unit tests for ``TorchTitanFp8Config``."""

import pytest
from pydantic import ValidationError

from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config


def test_defaults_disabled_with_safe_looped_fsdp2_flags() -> None:
    cfg = TorchTitanFp8Config()
    assert cfg.enabled is False
    assert cfg.fp8_recipe == "rowwise"
    assert cfg.regional_compile is True
    assert cfg.use_fsdp2 is False
    assert cfg.core_reshard_after_forward is False
    assert cfg.non_core_reshard_after_forward is True
    assert cfg.pipeline_parallel_degree == 1
    assert cfg.debug_steps == 20
    assert cfg.fail_on_non_finite is False
    assert "adaptive_delta" in cfg.skip_module_patterns
    assert "lm_head" in cfg.skip_module_patterns


def test_rejects_pipeline_parallel_gt_one_and_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        TorchTitanFp8Config(pipeline_parallel_degree=2)
    with pytest.raises(ValidationError):
        TorchTitanFp8Config(fp8_recipe="delayed")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TorchTitanFp8Config(bad_key=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TorchTitanFp8Config(debug_steps=-1)


def test_rowwise_with_gw_hp_output_gate_and_watchdog_interval() -> None:
    default_cfg = TorchTitanFp8Config()
    assert "output_gate" in default_cfg.skip_module_patterns
    assert default_cfg.watchdog_weight_interval == 500

    gw_hp_cfg = TorchTitanFp8Config(fp8_recipe="rowwise_with_gw_hp")
    assert gw_hp_cfg.fp8_recipe == "rowwise_with_gw_hp"

    disabled_watchdog = TorchTitanFp8Config(watchdog_weight_interval=0)
    assert disabled_watchdog.watchdog_weight_interval == 0

    with pytest.raises(ValidationError):
        TorchTitanFp8Config(watchdog_weight_interval=-1)
