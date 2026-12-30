"""Unit tests for TrainConfig strict Pydantic model (docs/specs/llm_pretrain.md §5 M4)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.training.engine.train_config import TrainConfig


def test_train_config_defaults_match_spec() -> None:
    """Requirement: M4 TrainConfig — bf16 default, save_every_steps=500, z_loss off."""
    cfg = TrainConfig()
    assert cfg.precision == "bf16"
    assert cfg.pure_bf16 is False
    assert cfg.eval_every_steps == 10000
    assert cfg.save_every_steps == 500
    assert cfg.save_only_best is False
    assert cfg.hf_sync.enabled is True
    assert cfg.hf_sync.repo_id == "basaanithanaveenkumar/helion"
    assert cfg.hf_sync.interval_hours == 2.0
    assert cfg.hf_sync.allow_patterns == [
        "latest.pt",
        "best_*.pt",
        "dataloader_state.json",
        "tb/**",
    ]
    assert cfg.z_loss_coeff == 0.0
    assert cfg.strict_grad_flow is True
    assert cfg.num_epochs is None
    assert cfg.mixed_depth_mode == "uniform"
    assert cfg.mixed_depth_phase_steps == 1000
    assert cfg.mixed_depth_loop_choices is None
    assert cfg.ensure_these_k_everystep is None
    assert cfg.best_metrics["val/next_token_error_rate"] == "min"
    assert cfg.best_metrics["val/loss"] == "min"


def test_train_config_loads_elr_looped_alternating_yaml() -> None:
    """Loads helion_800m_elr_looped_alternating.yaml with expected epoch and loop fields."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    raw = RecipeRunner().load_recipe(
        "configs/training/pretrain/helion_800m_elr_looped_alternating.yaml"
    )
    cfg = TrainConfig(**raw["training"])
    assert cfg.num_epochs == 1
    assert cfg.mixed_depth_mode == "alternating"
    assert cfg.mixed_depth_phase_steps == 1000


def test_train_config_loads_pretrain_yaml() -> None:
    """Requirement: §9.1 & M4 TrainConfig — loads configs/training/pretrain/config.yaml."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    raw = RecipeRunner().load_recipe("configs/training/pretrain/config.yaml")
    cfg = TrainConfig(**raw["training"])
    assert cfg.precision == "bf16"
    assert cfg.model_config_path == "configs/models/helion_1b.yaml"
    assert cfg.use_gradient_checkpointing is True
    assert cfg.optimizer is not None and cfg.optimizer["type"] == "muon"
    assert cfg.eval_every_steps == 10000
    assert cfg.save_every_steps == 500
    assert cfg.moe_aux_coeff == 0.01
    assert cfg.z_loss_coeff == 0.0001
    assert cfg.best_metrics["val/domain_loss/code"] == "min"


def test_train_config_rejects_fp8_fp4_unknown_fields_and_mutation() -> None:
    """Requirement: §3 & M4 TrainConfig — rejects fp8/fp4, extra keys, and mutation."""
    for bad_precision in ("fp8", "fp4", "int8"):
        with pytest.raises((ValidationError, ConfigSchemaError)):
            TrainConfig(precision=bad_precision)  # type: ignore[arg-type]

    with pytest.raises((ValidationError, ConfigSchemaError)):
        TrainConfig(unknown_key=123)  # type: ignore[call-arg]

    with pytest.raises((ValidationError, ConfigSchemaError)):
        TrainConfig(max_steps=0)

    cfg = TrainConfig()
    with pytest.raises(ValidationError):
        cfg.lr = 0.5  # type: ignore[misc]


def test_train_config_from_yaml_rejects_duplicate_or_unknown_keys(tmp_path: Path) -> None:
    """Requirement: §9.6 & StrictModel — duplicate or unknown YAML keys raise error."""
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("lr: 0.001\nlr: 0.002\n", encoding="utf-8")
    with pytest.raises((ConfigSchemaError, ValidationError, ValueError)):
        TrainConfig.from_yaml(dup_yaml)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("precision: fp8\n", encoding="utf-8")
    with pytest.raises((ConfigSchemaError, ValidationError)):
        TrainConfig.from_yaml(bad_yaml)


def test_train_config_allows_null_max_steps_only_with_num_epochs() -> None:
    """max_steps=None is valid when num_epochs is set and rejected otherwise."""
    cfg = TrainConfig(max_steps=None, num_epochs=1)
    assert cfg.max_steps is None
    assert cfg.num_epochs == 1
    with pytest.raises((ValidationError, ConfigSchemaError)):
        TrainConfig(max_steps=None, num_epochs=None)


def test_elr_looped_pretrain_configs_full_epoch_and_ckpt_intervals() -> None:
    """All full pretrain configs stream 100% for 1 epoch; 5B ckpt=2 and 8B ckpt=1."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    full_configs = (
        "config.yaml",
        "helion_800m.yaml",
        "helion_800m_elr_looped.yaml",
        "helion_800m_elr_looped_alternating.yaml",
        "helion_1b_elr_looped.yaml",
        "helion_2b_elr_looped.yaml",
        "helion_5b_elr_looped.yaml",
        "helion_7b_elr_looped.yaml",
        "helion_8b_elr_looped.yaml",
        "pi_co.yaml",
        "pi_co_looped.yaml",
        "pi_co_moe.yaml",
        "pi_co_moe_looped.yaml",
    )
    for name in full_configs:
        raw = RecipeRunner().load_recipe(f"configs/training/pretrain/{name}")
        cfg = TrainConfig(**raw["training"])
        assert cfg.max_steps is None, name
        assert cfg.num_epochs == 1, name
        assert cfg.use_rolling_cache is True, name
        assert cfg.eval_every_steps == 10_000, name
        assert cfg.save_every_steps == 500, name
    raw_5b = RecipeRunner().load_recipe("configs/training/pretrain/helion_5b_elr_looped.yaml")
    raw_8b = RecipeRunner().load_recipe("configs/training/pretrain/helion_8b_elr_looped.yaml")
    assert TrainConfig(**raw_5b["training"]).checkpoint_every_n_layers == 2
    assert TrainConfig(**raw_8b["training"]).checkpoint_every_n_layers == 1


def test_train_config_mixed_depth_loop_choices_and_ensure_these_k_validation() -> None:
    """Validates mixed_depth_loop_choices and ensure_these_k_everystep fields."""
    cfg = TrainConfig(mixed_depth_loop_choices=[1, 2, 4, 8], ensure_these_k_everystep=[1])
    assert cfg.mixed_depth_loop_choices == [1, 2, 4, 8]
    assert cfg.ensure_these_k_everystep == [1]

    cfg_multi = TrainConfig(ensure_these_k_everystep=[1, 2])
    assert cfg_multi.ensure_these_k_everystep == [1, 2]

    for bad_choices in ([], [0], [-1], [True], [1, 1, 4]):
        with pytest.raises((ValidationError, ConfigSchemaError)):
            TrainConfig(mixed_depth_loop_choices=bad_choices)  # type: ignore[arg-type]

    for bad_required in ([], [0], [-1], [True], [1, 1]):
        with pytest.raises((ValidationError, ConfigSchemaError)):
            TrainConfig(ensure_these_k_everystep=bad_required)  # type: ignore[arg-type]

    with pytest.raises((ValidationError, ConfigSchemaError)):
        TrainConfig(fixed_num_loops=4, ensure_these_k_everystep=[1])


def _expected_loop_choices(path: Path) -> list[int]:
    if path.stem.endswith("k1_5"):
        return [2, 4, 5]
    if path.stem.endswith("k1_6"):
        return [2, 4, 6]
    if path.stem.endswith("k1_8"):
        return [2, 4, 8]
    return [2, 4]


def test_8b_pretrain_configs_have_loop_choices_ensure_these_k_and_save_500() -> None:
    """All 8B configs use save_every_steps=500, exact loop choices, and ensure_these_k."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    config_paths = sorted(Path("configs/training/pretrain/helion_8b").glob("*.yaml"))
    config_paths += sorted(Path("configs/training/pretrain/helion_8b_looped").glob("*.yaml"))
    config_paths.append(Path("configs/training/pretrain/helion_8b_elr_looped.yaml"))
    assert len(config_paths) > 1

    runner = RecipeRunner()
    for path in config_paths:
        raw = runner.load_recipe(str(path))
        cfg = TrainConfig(**raw["training"])
        assert cfg.save_every_steps == 500, str(path)
        if path.name == "k4.yaml":
            assert cfg.fixed_num_loops == 4, str(path)
            assert cfg.mixed_depth_loop_choices is None, str(path)
            assert cfg.ensure_these_k_everystep is None, str(path)
        elif not cfg.use_mixed_depth_loops:
            assert cfg.ensure_these_k_everystep == [1], str(path)
        else:
            assert cfg.mixed_depth_loop_choices == _expected_loop_choices(path), str(path)
            assert cfg.ensure_these_k_everystep == [1], str(path)


def test_1b_2b_5b_7b_pretrain_and_model_configs() -> None:
    """1B/2B/5B/7B suites each have 10 valid pretrain and model configs."""
    import yaml

    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    for scale in ("helion_1b", "helion_2b", "helion_5b", "helion_7b"):
        pretrain_paths = sorted(Path(f"configs/training/pretrain/{scale}").glob("*.yaml"))
        model_paths = sorted(Path(f"configs/models/{scale}").glob("*.yaml"))
        assert len(pretrain_paths) == 10, scale
        assert len(model_paths) == 10, scale

        for path in pretrain_paths:
            raw = runner.load_recipe(str(path))
            runner.validate_recipe(raw)
            cfg = TrainConfig(**raw["training"])
            assert cfg.save_every_steps == 500, str(path)
            assert cfg.eval_every_steps == 10000, str(path)
            if "looped" in path.stem:
                assert cfg.use_mixed_depth_loops is True, str(path)
                assert cfg.mixed_depth_loop_choices == _expected_loop_choices(path), str(path)
                assert cfg.ensure_these_k_everystep == [1], str(path)
            else:
                assert cfg.use_mixed_depth_loops is False, str(path)
                assert cfg.mixed_depth_loop_choices is None, str(path)
                assert cfg.ensure_these_k_everystep is None, str(path)

        for model_path in model_paths:
            if "moe_e17" not in model_path.stem:
                continue
            model_raw = yaml.safe_load(model_path.read_text(encoding="utf-8"))
            ffn = model_raw["blocks"]["swa_1024_core"]["overrides"]["ops.ffn"]
            assert ffn["num_routed_experts"] == 16, str(model_path)
            assert ffn["num_shared_experts"] == 1, str(model_path)
            assert ffn["top_k"] == 2, str(model_path)
