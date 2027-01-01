"""Tests verifying parity and schema validity of the 700M 2-looped-blocks ablation configs."""

from pathlib import Path

import torch
import yaml

from helion.cli.train import _load_model_from_yaml, _load_train_config
from helion.core.builder import _StrictSafeLoader

_ABLATION_DIR = Path("configs/training/pretrain/two_looped_blocks/ablation_700m")
_BASELINE_YAML = _ABLATION_DIR / "baseline_single_core_k1_8_500.yaml"
_TWO_LOOPED_YAML = _ABLATION_DIR / "two_looped_blocks_k1_8_500.yaml"


def _load_raw(path: Path) -> dict[str, object]:
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    assert isinstance(data, dict)
    return data


def test_ablation_configs_load_as_valid_train_configs() -> None:
    """Both ablation YAMLs must parse cleanly via ``helion.cli.train._load_train_config``."""
    base_cfg = _load_train_config(_BASELINE_YAML)
    two_cfg = _load_train_config(_TWO_LOOPED_YAML)

    assert base_cfg.max_steps == 500
    assert base_cfg.seq_len == 2048
    assert base_cfg.pure_bf16 is True
    assert base_cfg.optimizer is not None
    assert base_cfg.optimizer["type"] == "muon_8bit"
    assert base_cfg.optimizer["use_kahan"] is True
    assert base_cfg.hf_sync.enabled is False
    assert base_cfg.batch_size == 1
    assert base_cfg.grad_accum_steps == 2
    assert base_cfg.mixed_depth_loop_choices == [2, 4, 6, 8]
    assert base_cfg.ensure_these_k_everystep == [1]
    assert base_cfg.use_rolling_cache is False
    assert base_cfg.auto_prepare_data is False
    assert two_cfg.max_steps == 500
    assert two_cfg.seq_len == 2048
    assert two_cfg.pure_bf16 is True
    assert two_cfg.hf_sync.enabled is False


def test_ablation_configs_match_except_model_and_output_paths() -> None:
    """Hyperparameters, seed, schedule, caches, and metrics must match identically."""
    base_raw = _load_raw(_BASELINE_YAML)
    two_raw = _load_raw(_TWO_LOOPED_YAML)

    base_train = dict(base_raw.pop("training"))  # type: ignore[arg-type]
    two_train = dict(two_raw.pop("training"))  # type: ignore[arg-type]

    assert base_train.pop("model_config") != two_train.pop("model_config")
    assert base_train.pop("output_dir") != two_train.pop("output_dir")
    assert base_train == two_train

    assert base_raw.pop("output_root") != two_raw.pop("output_root")
    base_stages = dict(base_raw.pop("stages"))  # type: ignore[arg-type]
    two_stages = dict(two_raw.pop("stages"))  # type: ignore[arg-type]
    base_pretrain = dict(base_stages["pretrain"])
    two_pretrain = dict(two_stages["pretrain"])
    assert base_pretrain.pop("model") != two_pretrain.pop("model")
    assert base_pretrain == two_pretrain
    assert base_raw == two_raw


def test_ablation_model_configs_build_with_max_loops_8() -> None:
    """Both referenced 700M model configs must build and expose ``max_loops == 8``."""
    base_cfg = _load_train_config(_BASELINE_YAML)
    two_cfg = _load_train_config(_TWO_LOOPED_YAML)

    assert base_cfg.model_config_path is not None
    assert two_cfg.model_config_path is not None
    with torch.device("meta"):
        base_model = _load_model_from_yaml(base_cfg.model_config_path)
        two_model = _load_model_from_yaml(two_cfg.model_config_path)

    assert getattr(base_model, "max_loops", None) == 8
    assert getattr(two_model, "max_loops", None) == 8
    assert getattr(base_model, "exec_order", None) == [
        "embed", "prelude", "core", "coda", "final_norm", "lm_head"
    ]
    assert getattr(two_model, "exec_order", None) == [
        "embed", "prelude", "core_first", "bridge_gqa", "core_second",
        "coda", "final_norm", "lm_head",
    ]
