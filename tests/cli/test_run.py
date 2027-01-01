"""CLI tests for unified helion-run entry point (docs/specs/llm_pretrain.md §5 M4 & §9.5)."""

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import yaml

import helion.cli.run
import helion.data
from helion.cli.run import main
from helion.core.errors.node_error import NodeError

_METRICS_YAML = Path(__file__).resolve().parents[2] / "configs" / "metrics" / "pretrain.yaml"
_TINY_LM_CFG: dict[str, Any] = {
    "type": "helion_lm",
    "vocab_size": 544,
    "model_dim": 32,
    "num_layers": 2,
    "num_heads": 4,
    "num_kv_heads": 2,
    "ffn_hidden_dim": 64,
    "first_k_dense_layers": 2,
    "num_routed_experts": 4,
    "num_shared_experts": 1,
    "top_k": 2,
    "expert_hidden_dim": 32,
    "max_seq_len": 32,
    "positional_encoding": "rope",
    "use_qk_norm": True,
    "use_mtp_head": False,
    "mtp_num_offsets": 4,
    "logit_softcap": None,
    "dropout": 0.0,
    "tie_embeddings": False,
}


def _discover_data_class(class_name: str) -> type[Any]:
    """Find a class in helion.data submodules by name."""
    for mod_info in pkgutil.walk_packages(helion.data.__path__, helion.data.__name__ + "."):
        module = importlib.import_module(mod_info.name)
        if hasattr(module, class_name):
            return getattr(module, class_name)
    raise LookupError(class_name)


def _pack_tiny_train_cache(tmp_path: Path) -> Path:
    """Create a tiny packed train cache directory."""
    bpe_cls = _discover_data_class("BpeTrainer")
    packer_cls = _discover_data_class("TokenPacker")
    texts = [
        "Unified CLI run test sentence in English for token packing. " * 6,
        "def unified_entry(val): return val + 42\n" * 6,
    ]
    if "vocab_size" in inspect.signature(bpe_cls.__init__).parameters:
        trained = bpe_cls(vocab_size=544).train(texts)
    else:
        trained = bpe_cls().train(texts, vocab_size=544)
    tok = trained[0] if isinstance(trained, tuple) else trained

    packer_kwargs: dict[str, Any] = {"tokenizer": tok}
    if "seq_len" in inspect.signature(packer_cls.__init__).parameters:
        packer_kwargs["seq_len"] = 16
    records = [{"text": texts[i % 2], "domain": ("english", "code")[i % 2]} for i in range(10)]
    packer_cls(**packer_kwargs).pack(records, output_dir=tmp_path / "cache", cache_key="train")
    return tmp_path / "cache" / "train"


def _write_tiny_train_run_yaml(tmp_path: Path) -> tuple[Path, Path]:
    """Build tiny packed cache, model YAML, and training config YAML for helion.cli.run."""
    train_cache = _pack_tiny_train_cache(tmp_path)
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump(dict(_TINY_LM_CFG)), encoding="utf-8")

    out_dir = tmp_path / "run_out"
    cfg_yaml = tmp_path / "run_train.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "precision": "fp32",
                "max_steps": 2,
                "batch_size": 2,
                "eval_every_steps": 2,
                "save_every_steps": 2,
                "output_dir": str(out_dir),
                "model_config": str(model_yaml),
                "train_cache_dir": str(train_cache),
                "metrics_config": str(_METRICS_YAML),
            }
        ),
        encoding="utf-8",
    )
    return cfg_yaml, out_dir


def test_cli_run_dispatches_training_yaml(tmp_path: Path) -> None:
    """Requirement: M4 cli.run — dispatches YAML config to training pipeline and returns 0."""
    cfg_yaml, out_dir = _write_tiny_train_run_yaml(tmp_path)
    assert main(["--config", str(cfg_yaml)]) == 0
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "train.log").is_file()


def _write_variant_recipe_tree(tmp_path: Path) -> Path:
    """Create isolated configs/{models,training,recipes} tree with a variant recipe."""
    train_cache = _pack_tiny_train_cache(tmp_path)
    for folder in ("models", "training", "recipes"):
        (tmp_path / "configs" / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "models" / "tiny_lm.yaml").write_text(
        yaml.safe_dump(dict(_TINY_LM_CFG)), encoding="utf-8"
    )
    (tmp_path / "configs" / "training" / "tiny_train.yaml").write_text(
        yaml.safe_dump({
            "precision": "fp32", "max_steps": 2, "batch_size": 2, "eval_every_steps": 2,
            "save_every_steps": 2, "seed": 42, "output_dir": "outputs/default_unused",
            "model_config": "configs/models/tiny_lm.yaml", "train_cache_dir": str(train_cache),
            "metrics_config": str(_METRICS_YAML),
        }),
        encoding="utf-8",
    )
    (tmp_path / "configs" / "recipes" / "base_pretrain.yaml").write_text(
        "pipeline: pretrain\noutput_root: outputs/default_root\nseed: 42\n"
        "stages:\n  pretrain:\n    model: tiny_lm\n    training: tiny_train\n",
        encoding="utf-8",
    )
    variant_yaml = tmp_path / "configs" / "recipes" / "custom_exp.yaml"
    variant_yaml.write_text(
        "base: base_pretrain.yaml\noverrides:\n  seed: 777\n  output_root: custom_outputs\n",
        encoding="utf-8",
    )
    return variant_yaml


def test_cli_run_dispatches_variant_recipe_with_overridden_seed_and_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requirement: §9.5 cli.run — variant recipe writes resolved_recipe and honors overrides."""
    variant_yaml = _write_variant_recipe_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["--config", str(variant_yaml)]) == 0

    stage_dir = tmp_path / "custom_outputs" / "custom_exp" / "pretrain"
    assert (stage_dir / "resolved_recipe.yaml").is_file()
    assert (stage_dir / "latest.pt").is_file() and (stage_dir / "train.log").is_file()
    assert not (tmp_path / "outputs" / "default_unused").exists()
    trainer_cfg = yaml.safe_load((stage_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert trainer_cfg["seed"] == 777
    assert Path(trainer_cfg["output_dir"]) == Path("custom_outputs/custom_exp/pretrain")


def test_cli_run_help_and_missing_file(tmp_path: Path) -> None:
    """Requirement: M4 cli.run — --help exits 0 and missing config fails cleanly."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0

    try:
        rc = main(["--config", str(tmp_path / "missing.yaml")])
        assert rc != 0
    except (FileNotFoundError, NodeError, SystemExit) as exc:
        if isinstance(exc, SystemExit):
            assert exc.code != 0


def test_run_dispatches_a100_sft_and_grpo_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirement: cli.run routes A100 GRPO configs to grpo_main and SFT configs to train_main."""
    grpo_calls: list[list[str]] = []
    train_calls: list[list[str]] = []

    def _fake_grpo_main(argv: list[str] | None = None) -> int:
        grpo_calls.append(list(argv or []))
        return 0

    def _fake_train_main(argv: list[str] | None = None) -> int:
        train_calls.append(list(argv or []))
        return 0

    monkeypatch.setattr(helion.cli.run, "grpo_main", _fake_grpo_main)
    monkeypatch.setattr(helion.cli.run, "train_main", _fake_train_main)

    grpo_argv = [
        "--config",
        "configs/training/grpo/helion_7b_mtp_elr_looped_moe_a100_bf16_grpo.yaml",
        "--max-steps",
        "5",
    ]
    assert helion.cli.run.main(grpo_argv) == 0
    assert grpo_calls == [grpo_argv]
    assert train_calls == []

    grpo_calls.clear()
    train_calls.clear()

    sft_argv = [
        "--config",
        "configs/training/sft/helion_7b_mtp_elr_looped_moe_a100_bf16_sft.yaml",
        "--max-steps",
        "5",
    ]
    assert helion.cli.run.main(sft_argv) == 0
    assert train_calls == [sft_argv]
    assert grpo_calls == []
