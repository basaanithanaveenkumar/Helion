"""Unit tests for Fp8Context and 800M precision-ablation TrainConfig YAMLs."""

import pytest
import torch

from helion.core.nodes.recipe_runner import RecipeRunner
from helion.training.engine.fp8_context import Fp8Context
from helion.training.engine.train_config import TrainConfig


def test_fp8_context_invalid_recipe_raises_value_error() -> None:
    """Invalid FP8 recipe name raises ValueError at construction."""
    with pytest.raises(ValueError, match="Invalid fp8_recipe"):
        Fp8Context(enabled=False, recipe="unsupported_recipe")


def test_fp8_context_disabled_is_noop() -> None:
    """Fp8Context(enabled=False) acts as a no-op context manager."""
    ctx = Fp8Context(enabled=False, recipe="delayed_scaling")
    with ctx as entered:
        assert entered is ctx
        x = torch.ones(2, 2) + 1.0
        assert torch.all(x == 2.0)


def test_fp8_context_enabled_raises_without_sm89_or_te(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fp8Context(enabled=True) raises RuntimeError when SM89+ / TE is unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 6))
    with pytest.raises(RuntimeError, match="SM89"):
        with Fp8Context(enabled=True, recipe="delayed_scaling"):
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        with Fp8Context(enabled=True, recipe="delayed_scaling"):
            pass


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/training/pretrain/helion_800m_bf16_adamw8bit.yaml",
        "configs/training/pretrain/helion_800m_pure_bf16_kahan_8bit.yaml",
        "configs/training/pretrain/helion_800m_fp8.yaml",
    ],
)
def test_800m_precision_ablation_configs_validate_with_train_config(config_path: str) -> None:
    """All three 800M precision-ablation YAML configs validate with TrainConfig."""
    raw = RecipeRunner().load_recipe(config_path)
    cfg = TrainConfig(**raw["training"])
    assert cfg.model_config_path == "configs/models/helion_800m.yaml"
