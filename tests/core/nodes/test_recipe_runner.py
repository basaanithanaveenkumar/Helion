"""Unit tests for Section 9.5 RecipeRunner inheritance, overrides, cycles, and persistence."""

from pathlib import Path

import pytest

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.nodes.recipe_runner import RecipeRunner


def test_recipe_runner_loads_pretrain_and_variant_example_custom() -> None:
    """Requirement: §9.5 RecipeRunner — loads pretrain.yaml and base/overrides variant recipe."""
    runner = RecipeRunner()
    base = runner.load_recipe("configs/recipes/pretrain.yaml")
    assert base["pipeline"] == "pretrain"
    assert base["seed"] == 42
    assert base["output_root"] == "outputs/runs"
    assert base["stages"]["pretrain"]["model"] == "deepseek_v4_pro_moe"

    variant = runner.load_recipe("configs/recipes/example_custom.yaml")
    assert variant["seed"] == 7
    assert variant["output_root"] == "outputs/experiments"
    assert variant["stages"]["pretrain"]["training"] == "pretrain"
    assert variant["stages"]["pretrain"]["model"] == "deepseek_v4_pro_moe"
    assert variant["evaluation"]["checkpoint"] == "pretrain"


def test_recipe_runner_dotted_overrides_and_schema_rejections(tmp_path: Path) -> None:
    """Requirement: §9.5/§9.6 — merges nested dotted overrides; rejects extra or duplicate keys."""
    runner = RecipeRunner()
    base_abs = Path("configs/recipes/pretrain.yaml").resolve()

    nested = tmp_path / "nested_variant.yaml"
    nested.write_text(
        f"base: {base_abs}\n"
        "overrides:\n"
        "  seed: 123\n"
        "  stages.pretrain.init_from: outputs/runs/pretrain/pretrain/latest.pt\n",
        encoding="utf-8",
    )
    merged = runner.load_recipe(nested)
    assert merged["seed"] == 123
    assert merged["stages"]["pretrain"]["init_from"] == "outputs/runs/pretrain/pretrain/latest.pt"
    assert merged["stages"]["pretrain"]["losses"] == ["pretrain"]

    extra_keys = tmp_path / "bad_variant.yaml"
    extra_keys.write_text(f"base: {base_abs}\nseed: 99\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError, match="extra keys"):
        runner.load_recipe(extra_keys)

    bad_base = tmp_path / "bad_base.yaml"
    bad_base.write_text("pipeline: pretrain\nseed: 42\nunknown_top_key: true\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError, match="unknown top-level keys"):
        runner.load_recipe(bad_base)

    bad_overrides = tmp_path / "bad_overrides.yaml"
    bad_overrides.write_text(f"base: {base_abs}\noverrides:\n  - not_a_dict\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError, match="overrides"):
        runner.load_recipe(bad_overrides)

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("seed: 1\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError, match="Duplicate YAML key"):
        runner.load_recipe(dup_yaml)


def test_recipe_runner_detects_circular_base_inheritance(tmp_path: Path) -> None:
    """Requirement: §9.6 RecipeRunner — circular 'base:' inheritance raises CycleError."""
    runner = RecipeRunner()
    rec_a = tmp_path / "cycle_a.yaml"
    rec_b = tmp_path / "cycle_b.yaml"
    rec_a.write_text("base: cycle_b.yaml\noverrides:\n  seed: 1\n", encoding="utf-8")
    rec_b.write_text("base: cycle_a.yaml\noverrides:\n  seed: 2\n", encoding="utf-8")

    with pytest.raises(CycleError, match="Circular recipe"):
        runner.load_recipe(rec_a)

    self_cycle = tmp_path / "self_cycle.yaml"
    self_cycle.write_text("base: self_cycle.yaml\n", encoding="utf-8")
    with pytest.raises(CycleError, match="Circular recipe"):
        runner.load_recipe(self_cycle)


def test_recipe_runner_stage_output_dir_and_atomic_save_resolved_recipe(tmp_path: Path) -> None:
    """Requirement: §9.5 — resolves <output_root>/<recipe>/<stage> and writes resolved_recipe."""
    runner = RecipeRunner()
    variant = runner.load_recipe("configs/recipes/example_custom.yaml")
    stage_dir = runner.stage_output_dir(variant, "example_custom", "pretrain")
    assert stage_dir == Path("outputs/experiments/example_custom/pretrain")
    assert runner.stage_output_dir({}, "run_a", "pretrain") == Path("outputs/runs/run_a/pretrain")

    out_dir = tmp_path / "experiments" / "example_custom" / "pretrain"
    saved = runner.save_resolved_recipe(variant, out_dir)
    assert saved == out_dir / "resolved_recipe.yaml"
    assert saved.is_file()
    assert not saved.with_suffix(".yaml.tmp").exists()
    assert runner.load_yaml(saved) == variant
