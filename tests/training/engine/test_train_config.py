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
        "*.yaml",
        "tb/**",
    ]
    assert cfg.z_loss_coeff == 0.0
    assert cfg.strict_grad_flow is True
    assert cfg.num_epochs is None
    assert cfg.mixed_depth_mode == "uniform"
    assert cfg.mixed_depth_phase_steps == 1000
    assert cfg.mixed_depth_loop_choices is None
    assert cfg.ensure_these_k_everystep is None
    assert cfg.best_metrics["val/loss"] == "min"
    assert cfg.best_metrics["val/perplexity"] == "min"
    assert cfg.best_metrics["val/bits_per_byte"] == "min"
    assert "val/next_token_error_rate" not in cfg.best_metrics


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


def test_train_config_rejects_accum_one_when_k1_excluded_from_loop_choices() -> None:
    """Rejects grad_accum_steps=1 with loop choices excluding 1 unless k=1 is guaranteed."""
    for frac in (0.5, 0.0):
        with pytest.raises((ValidationError, ConfigSchemaError), match="never run k=1"):
            TrainConfig(
                use_mixed_depth_loops=True,
                grad_accum_steps=1,
                mixed_depth_loop_choices=[2, 4, 8],
                mixed_depth_k1_override_fraction=frac,
            )

    cfg_accum2 = TrainConfig(
        use_mixed_depth_loops=True,
        grad_accum_steps=2,
        mixed_depth_loop_choices=[2, 4, 8],
        mixed_depth_k1_override_fraction=0.5,
    )
    assert cfg_accum2.grad_accum_steps == 2

    cfg_with_k1 = TrainConfig(
        use_mixed_depth_loops=True,
        grad_accum_steps=1,
        mixed_depth_loop_choices=[1, 2, 4, 8],
        mixed_depth_k1_override_fraction=0.5,
    )
    assert cfg_with_k1.mixed_depth_loop_choices == [1, 2, 4, 8]

    cfg_pure_k1 = TrainConfig(
        use_mixed_depth_loops=True,
        grad_accum_steps=1,
        mixed_depth_mode="warmup_then_sample",
        mixed_depth_warmup_fraction=1.0,
        mixed_depth_loop_choices=[2, 4, 8],
        mixed_depth_k1_override_fraction=0.5,
    )
    assert cfg_pure_k1.mixed_depth_warmup_fraction == 1.0

    cfg_frac_one = TrainConfig(
        use_mixed_depth_loops=True,
        grad_accum_steps=1,
        mixed_depth_loop_choices=[2, 4, 8],
        mixed_depth_k1_override_fraction=1.0,
    )
    assert cfg_frac_one.mixed_depth_k1_override_fraction == 1.0


_EXPECTED_LOOP_CHOICES: dict[str, list[int]] = {
    "k1_4": [2, 4],
    "k1_5": [2, 4, 5],
    "k1_6": [2, 4, 6],
    "k1_8": [2, 4, 8],
}


def _expected_loop_choices(filename: str) -> list[int] | None:
    """Return expected mixed_depth_loop_choices for a helion_7b/8b config filename."""
    stem = Path(filename).stem
    for suffix, choices in _EXPECTED_LOOP_CHOICES.items():
        if stem.endswith(suffix):
            return choices
    return None


def test_8b_pretrain_configs_have_loop_choices_ensure_these_k_and_save_500() -> None:
    """All 8B configs use save_every_steps=500 and normalized shuffled-bag loop choices."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    suite_8b = sorted(Path("configs/training/pretrain/helion_8b").glob("*.yaml"))
    assert len(suite_8b) == 10

    runner = RecipeRunner()
    for path in suite_8b:
        raw = runner.load_recipe(str(path))
        cfg = TrainConfig(**raw["training"])
        assert cfg.save_every_steps == 500, str(path)
        assert cfg.eval_every_steps == 8000, str(path)
        assert cfg.grad_accum_steps == 4, str(path)
        assert cfg.mixed_depth_k1_override_fraction == 0.0, str(path)
        expected = _expected_loop_choices(path.name)
        if expected is None:
            assert path.name in ("dense.yaml", "moe_e17.yaml"), str(path)
            assert cfg.use_mixed_depth_loops is False, str(path)
            assert cfg.mixed_depth_loop_choices is None, str(path)
            assert cfg.ensure_these_k_everystep is None, str(path)
        else:
            assert cfg.use_mixed_depth_loops is True, str(path)
            assert cfg.mixed_depth_mode == "warmup_then_sample", str(path)
            assert cfg.mixed_depth_warmup_steps == 20000, str(path)
            assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8], str(path)
            assert cfg.ensure_these_k_everystep == [1], str(path)

    legacy_paths = sorted(Path("configs/training/pretrain/helion_8b_looped").glob("*.yaml"))
    legacy_paths.append(Path("configs/training/pretrain/helion_8b_elr_looped.yaml"))
    assert len(legacy_paths) > 1
    for path in legacy_paths:
        raw = runner.load_recipe(str(path))
        cfg = TrainConfig(**raw["training"])
        assert cfg.save_every_steps == 500, str(path)
        if path.name == "k4.yaml":
            assert cfg.fixed_num_loops == 4, str(path)
            assert cfg.mixed_depth_loop_choices is None, str(path)
            assert cfg.ensure_these_k_everystep is None, str(path)
        else:
            assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8], str(path)
            assert cfg.ensure_these_k_everystep == [1], str(path)
            assert cfg.mixed_depth_k1_override_fraction == 0.0, str(path)


def test_7b_pretrain_and_model_configs_mirror_8b() -> None:
    """All 10 helion_7b pretrain and model configs validate and mirror the 8B suite."""
    import yaml

    from helion.core.nodes.recipe_runner import RecipeRunner

    pretrain_7b = sorted(
        p
        for p in Path("configs/training/pretrain/helion_7b").glob("*.yaml")
        if "_fp8_" not in p.name
    )
    models_7b = sorted(Path("configs/models/helion_7b").glob("*.yaml"))
    pretrain_8b = sorted(Path("configs/training/pretrain/helion_8b").glob("*.yaml"))
    assert len(pretrain_7b) == 10
    assert len(models_7b) == 10
    assert [p.name for p in pretrain_7b] == [p.name for p in pretrain_8b]
    assert [p.name for p in models_7b] == [p.name for p in pretrain_7b]

    runner = RecipeRunner()
    for path in pretrain_7b:
        raw = runner.load_recipe(str(path))
        runner.validate_recipe(raw)
        cfg = TrainConfig(**raw["training"])
        assert cfg.model_config_path == f"configs/models/helion_7b/{path.name}", str(path)
        assert cfg.save_every_steps == 500, str(path)
        assert cfg.eval_every_steps == 8000, str(path)
        assert cfg.grad_accum_steps == 4, str(path)
        assert cfg.optimizer is not None, str(path)
        assert cfg.optimizer["lr"] == pytest.approx(0.015), str(path)
        assert cfg.z_loss_coeff == pytest.approx(1e-5), str(path)
        assert cfg.mixed_depth_k1_override_fraction == 0.0, str(path)
        expected = _expected_loop_choices(path.name)
        if expected is None:
            assert path.name in ("dense.yaml", "moe_e17.yaml"), str(path)
            assert cfg.use_mixed_depth_loops is False, str(path)
            assert cfg.mixed_depth_loop_choices is None, str(path)
            assert cfg.ensure_these_k_everystep is None, str(path)
        else:
            assert cfg.use_mixed_depth_loops is True, str(path)
            assert cfg.mixed_depth_mode == "warmup_then_sample", str(path)
            assert cfg.mixed_depth_warmup_steps == 20000, str(path)
            assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8], str(path)
            assert cfg.ensure_these_k_everystep == [1], str(path)

    raw_7b_legacy = runner.load_recipe("configs/training/pretrain/helion_7b_elr_looped.yaml")
    assert TrainConfig(**raw_7b_legacy["training"]).z_loss_coeff == pytest.approx(1e-5)

    for model_path in models_7b:
        if "moe_e17" not in model_path.name:
            continue
        model_raw = yaml.safe_load(model_path.read_text(encoding="utf-8"))
        ffn = model_raw["blocks"]["swa_1024_core"]["overrides"]["ops.ffn"]
        assert ffn["type"] == "moe_ffn", str(model_path)
        assert ffn["num_shared_experts"] == 1, str(model_path)
        assert ffn["num_routed_experts"] == 16, str(model_path)
        assert ffn["top_k"] == 2, str(model_path)


def _stage_gwl_pattern(module: object) -> str:
    """Return the G/W/L attention sequence string for a stage module."""
    from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
    from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention

    chars: list[str] = []
    for sub in module.modules():  # type: ignore[attr-defined]
        if isinstance(sub, SlidingWindowAttention):
            if sub.window_size == 1024:
                chars.append("L")
            elif sub.window_size == 2048:
                chars.append("W")
            else:
                raise AssertionError(f"Unexpected window_size={sub.window_size}")
        elif isinstance(sub, GroupedQueryAttention):
            chars.append("G")
    return "".join(chars)


def test_7b_and_8b_dense_models_match_symmetric_gwl_patterns() -> None:
    """All 10 7B models match 14+28+14 (56L) and 5 8B dense models match 15+30+15 (60L)."""
    import torch
    import yaml

    from helion.core.nodes.elr_loop_runner import ElrLoopRunner
    from helion.core.nodes.elr_sublayer_modulator import ElrSublayerModulator
    from helion.core.nodes.graph_module import GraphModule
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    model_paths = sorted(Path("configs/models/helion_7b").glob("*.yaml")) + sorted(
        Path("configs/models/helion_8b").glob("dense*.yaml")
    )
    assert len(model_paths) == 15

    expander = SequentialModelExpander()
    for path in model_paths:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        _, spec, blocks = expander.expand(raw)
        with torch.device("meta"):
            model = GraphModule(spec, level="model", block_defs=blocks)

        is_looped = isinstance(model.core, ElrLoopRunner)
        core_stage = model.core.block if is_looped else model.core
        is_7b = path.parent.name == "helion_7b"
        if is_7b:
            assert _stage_gwl_pattern(model.prelude) == "GGWLLLWGWLLLWG", str(path)
            assert _stage_gwl_pattern(core_stage) == "GWLLWGWLLLWGWLLWGWLLLWGWLLWG", str(path)
            assert _stage_gwl_pattern(model.coda) == "GWLLLWGWLLLWGG", str(path)
            expected_counts = (0, 28, 14) if is_looped else (0, 0, 0)
        else:
            assert _stage_gwl_pattern(model.prelude) == "GGWLLLLWGWLLLWG", str(path)
            assert _stage_gwl_pattern(core_stage) == "GWLLLLWGWLLLLWGWLLLLWGWLLLLLWG", str(path)
            assert _stage_gwl_pattern(model.coda) == "GWLLLWGWLLLLWGG", str(path)
            expected_counts = (0, 30, 15) if is_looped else (0, 0, 0)

        counts = tuple(
            sum(1 for m in stage.modules() if isinstance(m, ElrSublayerModulator))
            for stage in (model.prelude, core_stage, model.coda)
        )
        assert counts == expected_counts, f"{path}: got {counts}, expected {expected_counts}"


def test_1b_2b_5b_pretrain_and_model_configs() -> None:
    """All 1B/2B/5B pretrain and model configs validate and match the shuffled-bag recipe."""
    import yaml

    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    for scale in ("helion_1b", "helion_2b", "helion_5b"):
        pretrain_paths = sorted(Path(f"configs/training/pretrain/{scale}").glob("*.yaml"))
        model_paths = sorted(Path(f"configs/models/{scale}").glob("*.yaml"))
        assert len(pretrain_paths) == 10, scale
        assert len(model_paths) == 10, scale
        assert [p.name for p in model_paths] == [p.name for p in pretrain_paths]

        for path in pretrain_paths:
            raw = runner.load_recipe(str(path))
            runner.validate_recipe(raw)
            cfg = TrainConfig(**raw["training"])
            assert cfg.model_config_path == f"configs/models/{scale}/{path.name}", str(path)
            assert cfg.save_every_steps == 500, str(path)
            assert cfg.eval_every_steps == 8000, str(path)
            assert cfg.grad_accum_steps == 4, str(path)
            assert cfg.mixed_depth_k1_override_fraction == 0.0, str(path)
            expected = _expected_loop_choices(path.name)
            if expected is None:
                assert cfg.use_mixed_depth_loops is False, str(path)
                assert cfg.mixed_depth_loop_choices is None, str(path)
                assert cfg.ensure_these_k_everystep is None, str(path)
            else:
                assert cfg.use_mixed_depth_loops is True, str(path)
                assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8], str(path)
                assert cfg.ensure_these_k_everystep == [1], str(path)

        for model_path in model_paths:
            if "moe_e17" not in model_path.name:
                continue
            model_raw = yaml.safe_load(model_path.read_text(encoding="utf-8"))
            ffn = model_raw["blocks"]["swa_1024_core"]["overrides"]["ops.ffn"]
            assert ffn["type"] == "moe_ffn", str(model_path)
            assert ffn["num_shared_experts"] == 1, str(model_path)
            assert ffn["num_routed_experts"] == 16, str(model_path)
            assert ffn["top_k"] == 2, str(model_path)


def test_700m_looped_pretrain_configs_default_2468_loop_choices() -> None:
    """All helion_700m looped pretrain configs default to [2, 4, 6, 8] anchored with k=1."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    looped_700m = sorted(Path("configs/training/pretrain/helion_700m").glob("*_looped_*.yaml"))
    assert len(looped_700m) == 8
    runner = RecipeRunner()
    for path in looped_700m:
        raw = runner.load_recipe(str(path))
        cfg = TrainConfig(**raw["training"])
        assert cfg.use_mixed_depth_loops is True, str(path)
        assert cfg.mixed_depth_mode == "warmup_then_sample", str(path)
        assert cfg.mixed_depth_warmup_steps == 8000, str(path)
        assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8], str(path)
        assert cfg.ensure_these_k_everystep == [1], str(path)
        assert cfg.mixed_depth_k1_override_fraction == 0.0, str(path)


def test_7b_model_configs_56_layers_and_moe_aux_loss_shapes() -> None:
    """All 10 7B models have 56 layers; all 5 MoE 7B models match stacked aux_loss shapes."""
    import yaml

    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    models_7b = sorted(Path("configs/models/helion_7b").glob("*.yaml"))
    assert len(models_7b) == 10
    for path in models_7b:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert raw["defaults"]["num_layers"] == 56, str(path)
        expected_eff = 84 if "looped" in path.name else 56
        assert raw["defaults"]["effective_depth"] == expected_eff, str(path)

    moe_7b = sorted(Path("configs/models/helion_7b").glob("moe_e17*.yaml"))
    assert len(moe_7b) == 5
    expander = SequentialModelExpander()
    expected_shapes = {
        "l1_aux_loss": [2],
        "l2_aux_loss": [3],
        "l3_aux_loss": [2],
        "l4_aux_loss": [3],
        "l5_aux_loss": [2],
        "g4_aux_loss": [],
        "w9_aux_loss": [],
        "w10_aux_loss": [],
        "g5_aux_loss": [],
    }
    for path in moe_7b:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        model_name, _, _ = expander.expand(raw)
        core_out = raw["blocks"]["core_block"]["outputs"]
        model_out = raw["models"][model_name]["outputs"]
        for key, shape in expected_shapes.items():
            assert core_out[key]["shape"] == shape, f"{path}: core {key}"
            assert model_out[key]["shape"] == shape, f"{path}: model {key}"


def test_7b_rtx6000_fp8_config_and_fused_projections() -> None:
    """Validates 7B RTX6000 FP8 pretrain config and fused projections on dense_looped_k1_8."""
    import torch
    import yaml

    from helion.core.nodes.graph_module import GraphModule
    from helion.core.nodes.recipe_runner import RecipeRunner
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander
    from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
    from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
    from helion.nn.layers.feedforward.swiglu import SwiGLU

    runner = RecipeRunner()
    raw = runner.load_recipe(
        "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml"
    )
    runner.validate_recipe(raw)
    cfg = TrainConfig(**raw["training"])
    assert cfg.torch_titan_fp8.enabled is True
    assert cfg.torch_titan_fp8.fp8_recipe == "mxfp8"
    assert cfg.use_compile is False
    assert cfg.checkpoint_every_n_layers == 4
    assert cfg.mixed_depth_warmup_steps == 10000
    assert cfg.save_every_steps == 1000
    assert cfg.histogram_every_steps == 0
    assert cfg.optimizer is not None
    assert cfg.optimizer["lr"] == pytest.approx(0.015)
    assert cfg.z_loss_coeff == pytest.approx(1e-5)

    model_raw = yaml.safe_load(
        Path("configs/models/helion_7b/dense_looped_k1_8.yaml").read_text(encoding="utf-8")
    )
    _, spec, blocks = SequentialModelExpander().expand(model_raw)
    with torch.device("meta"):
        model = GraphModule(spec, level="model", block_defs=blocks)

    attn_count = 0
    swiglu_count = 0
    for mod in model.modules():
        if isinstance(mod, (GroupedQueryAttention, SlidingWindowAttention)):
            attn_count += 1
            assert mod.use_fused_projections is True
            assert hasattr(mod, "qkv_projection")
        elif isinstance(mod, SwiGLU):
            swiglu_count += 1
            assert mod.use_fused_projections is True
            assert hasattr(mod, "gate_up")
    assert attn_count > 0
    assert swiglu_count > 0


def test_7b_fp8_non_looped_config_and_launch_scripts() -> None:
    """Validates 7B non-looped FP8 pretrain config and both 7B FP8 launch scripts."""
    import os

    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    raw = runner.load_recipe("configs/training/pretrain/helion_7b/dense_fp8_rtx6000.yaml")
    runner.validate_recipe(raw)
    cfg = TrainConfig(**raw["training"])
    assert cfg.model_config_path == "configs/models/helion_7b/dense.yaml"
    assert cfg.torch_titan_fp8.enabled is True
    assert cfg.torch_titan_fp8.fp8_recipe == "mxfp8"
    assert cfg.torch_titan_fp8.regional_compile is True
    assert cfg.use_compile is False
    assert cfg.use_mixed_depth_loops is False
    assert cfg.checkpoint_every_n_layers == 4
    assert cfg.save_every_steps == 1000
    assert cfg.histogram_every_steps == 0
    assert cfg.optimizer is not None
    assert cfg.optimizer["type"] == "muon_8bit"
    assert cfg.optimizer["lr"] == pytest.approx(0.015)
    assert cfg.z_loss_coeff == pytest.approx(1e-5)

    expected_scripts = (
        (
            Path("scripts/fp8_7B_looped.sh"),
            "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml",
        ),
        (
            Path("scripts/fp8_7B_non_looped.sh"),
            "configs/training/pretrain/helion_7b/dense_fp8_rtx6000.yaml",
        ),
    )
    for script_path, expected_cfg in expected_scripts:
        assert script_path.is_file(), str(script_path)
        assert os.access(script_path, os.X_OK), str(script_path)
        text = script_path.read_text(encoding="utf-8")
        assert expected_cfg in text, str(script_path)
        assert "torchao" in text, str(script_path)
        assert "helion-train" in text, str(script_path)
        assert "SKIP_DEPS" in text, str(script_path)


def test_rolling_cache_wsd_pretrain_configs_have_explicit_warmup_steps() -> None:
    """All 55 open-ended rolling-cache WSD pretrain configs set warmup_steps=2000."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    scales = (
        "helion_1b",
        "helion_2b",
        "helion_5b",
        "helion_7b",
        "helion_8b",
        "helion_8b_looped",
    )
    matched_paths: list[Path] = []
    for scale in scales:
        for path in sorted(Path(f"configs/training/pretrain/{scale}").glob("*.yaml")):
            if path.name == "wsd_micro_anneal.yaml":
                continue
            raw = runner.load_recipe(str(path))
            cfg = TrainConfig(**raw["training"])
            if cfg.max_steps is not None:
                continue
            if cfg.schedule is None or cfg.schedule.get("type") != "wsd":
                continue
            matched_paths.append(path)
            assert cfg.schedule.get("warmup_steps") == 2000, str(path)

    assert len(matched_paths) == 55


def test_pretrain_metrics_yaml_tier1_and_7b_rtx6000_best_metrics() -> None:
    """Validates Tier 1 metrics in configs/metrics/pretrain.yaml and 7B RTX6000 best_metrics."""
    import yaml

    from helion.core.nodes.recipe_runner import RecipeRunner

    metrics_raw = yaml.safe_load(Path("configs/metrics/pretrain.yaml").read_text(encoding="utf-8"))
    by_type = {entry["type"]: entry for entry in metrics_raw["metrics"]}

    for metric_name in ("loss_ce", "perplexity", "perplexity_by_loop", "bits_per_byte"):
        assert metric_name in by_type, f"Missing {metric_name} in configs/metrics/pretrain.yaml"
        entry = by_type[metric_name]
        assert entry["every_n_steps"] == 25, metric_name
        assert entry["log_console"] is True, metric_name
        assert entry["log_tensorboard"] is True, metric_name

    assert "next_token_error_rate" not in by_type

    runner = RecipeRunner()
    for cfg_path in (
        "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml",
        "configs/training/pretrain/helion_7b/dense_fp8_rtx6000.yaml",
    ):
        raw = runner.load_recipe(cfg_path)
        cfg = TrainConfig(**raw["training"])
        for key in ("val/loss", "val/perplexity", "val/bits_per_byte"):
            assert key in cfg.best_metrics, f"{cfg_path} missing {key} in best_metrics"
        assert "val/next_token_error_rate" not in cfg.best_metrics


def test_7b_dense_looped_rtx6000_loop_depth_loss_weight_block() -> None:
    """Requirement: 7B dense_looped_k1_8_fp8_rtx6000.yaml sets loop_depth_loss_weight."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    raw = RecipeRunner().load_recipe(
        "configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml"
    )
    cfg = TrainConfig(**raw["training"])
    ldw = cfg.loop_depth_loss_weight
    assert ldw.enabled is False
    assert ldw.mode == "proportional"
    assert ldw.base_weight == pytest.approx(1.0)
    assert ldw.step_increment == pytest.approx(0.10)
    assert ldw.max_bonus == pytest.approx(0.80)
    assert ldw.normalize_across_step is False
    assert ldw.scale_aux_losses is False


def test_train_config_rejects_seq_len_one_when_mtp_enabled() -> None:
    """Spec 2.12: seq_len=1 is rejected with mtp enabled, allowed at seq_len=2 or without mtp."""
    from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig

    mtp_cfg = DeepSeekMtpConfig(variant="elr_looped_moe")
    with pytest.raises((ValidationError, ConfigSchemaError), match="seq_len must be >= 2"):
        TrainConfig(seq_len=1, mtp=mtp_cfg)

    cfg_mtp_ok = TrainConfig(seq_len=2, mtp=mtp_cfg)
    assert cfg_mtp_ok.seq_len == 2

    cfg_no_mtp_ok = TrainConfig(seq_len=1, mtp=None)
    assert cfg_no_mtp_ok.seq_len == 1


def test_wsd_pretrain_mix_interleave_unit_tokens_is_8193() -> None:
    """Spec 2.12: wsd_pretrain.yaml aligns interleave_unit_tokens to 8193 (seq_len + 1)."""
    import yaml

    raw = yaml.safe_load(Path("configs/data/mixes/wsd_pretrain.yaml").read_text(encoding="utf-8"))
    assert raw["interleave_unit_tokens"] == 8193
