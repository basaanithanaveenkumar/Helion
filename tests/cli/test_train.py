"""CLI tests for helion-train entry point (docs/specs/llm_pretrain.md §4 & §5 M4)."""

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

import helion.data
from helion.cli.train import main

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


def _write_tiny_caches(tmp_path: Path) -> Path:
    """Create tiny deterministic train/val packed token caches."""
    bpe_cls = _discover_data_class("BpeTrainer")
    packer_cls = _discover_data_class("TokenPacker")
    texts = [
        "Helion smoke CLI English document for deterministic packing. " * 6,
        "def cli_train_test(val): return val * 3 + 1\n" * 6,
    ]
    if "vocab_size" in inspect.signature(bpe_cls.__init__).parameters:
        trained = bpe_cls(vocab_size=544).train(texts)
    else:
        trained = bpe_cls().train(texts, vocab_size=544)
    tok = trained[0] if isinstance(trained, tuple) else trained

    packer_kwargs: dict[str, Any] = {"tokenizer": tok}
    if "seq_len" in inspect.signature(packer_cls.__init__).parameters:
        packer_kwargs["seq_len"] = 16
    packer = packer_cls(**packer_kwargs)
    records = [{"text": texts[i % 2], "domain": ("english", "code")[i % 2]} for i in range(12)]
    cache_root = tmp_path / "caches"
    packer.pack(records, output_dir=cache_root, cache_key="train")
    packer.pack(records[:6], output_dir=cache_root, cache_key="val")
    return cache_root


def _prepare_tiny_cli_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Write tiny model YAML, packed caches, and TrainConfig YAML to tmp_path."""
    cache_root = _write_tiny_caches(tmp_path)
    raw_model = yaml.safe_load(
        Path("configs/models/helion_smoke.yaml").read_text(encoding="utf-8")
    )
    target = raw_model["model"] if isinstance(raw_model.get("model"), dict) else raw_model
    for key, val in _TINY_DIMS.items():
        if key in target:
            target[key] = val
    model_yaml = tmp_path / "tiny_model.yaml"
    model_yaml.write_text(yaml.safe_dump(raw_model), encoding="utf-8")

    out_dir = tmp_path / "cli_out"
    train_yaml = tmp_path / "train_cfg.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "precision": "fp32",
                "max_steps": 2,
                "batch_size": 2,
                "eval_every_steps": 2,
                "save_every_steps": 2,
                "output_dir": str(out_dir),
                "model_config": str(model_yaml),
                "train_cache_dir": str(cache_root / "train"),
                "val_cache_dir": str(cache_root / "val"),
                "metrics_config": "configs/metrics/pretrain.yaml",
            }
        ),
        encoding="utf-8",
    )
    return train_yaml, out_dir


def test_cli_train_runs_and_resumes(tmp_path: Path) -> None:
    """Requirement: M4 cli.train — parses --config/--max-steps/--resume and saves checkpoints."""
    train_yaml, out_dir = _prepare_tiny_cli_fixture(tmp_path)
    assert main(["--config", str(train_yaml), "--max-steps", "2"]) == 0
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "train.log").is_file()

    resume_args = [
        "--config",
        str(train_yaml),
        "--resume",
        str(out_dir / "latest.pt"),
        "--max-steps",
        "4",
    ]
    assert main(resume_args) == 0
    latest_state = torch.load(out_dir / "latest.pt", map_location="cpu")
    assert latest_state["step"] == 4


def test_cli_train_help_exits_zero() -> None:
    """Requirement: M4 cli.train — --help exits cleanly with status 0."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
