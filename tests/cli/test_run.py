"""CLI tests for unified helion-run entry point (docs/specs/llm_pretrain.md §5 M4)."""

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import yaml

import helion.data
from helion.cli.run import main
from helion.core.errors.node_error import NodeError

_TINY_DIMS: dict[str, int] = {
    "vocab_size": 544,
    "model_dim": 32,
    "hidden_dim": 32,
    "ffn_dim": 64,
    "intermediate_dim": 64,
    "moe_ffn_dim": 32,
    "expert_ffn_dim": 32,
    "shared_ffn_dim": 32,
    "num_layers": 2,
    "num_heads": 4,
    "num_kv_heads": 2,
    "max_seq_len": 32,
    "num_experts": 4,
    "num_routed_experts": 4,
    "num_shared_experts": 1,
    "top_k": 2,
    "first_k_dense_layers": 2,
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
    raw_model = yaml.safe_load(
        Path("configs/models/helion_smoke.yaml").read_text(encoding="utf-8")
    )
    target = raw_model["model"] if isinstance(raw_model.get("model"), dict) else raw_model
    for key, val in _TINY_DIMS.items():
        if key in target:
            target[key] = val
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump(raw_model), encoding="utf-8")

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
                "metrics_config": "configs/metrics/pretrain.yaml",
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
