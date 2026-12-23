"""Held-out end-to-end M4 verification tests (docs/specs/llm_pretrain.md §3, §4, §5 M4)."""

import importlib
import inspect
import math
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

import helion.data
import helion.losses
import helion.metrics.diagnostics  # noqa: F401
import helion.metrics.performance  # noqa: F401
import helion.metrics.quality  # noqa: F401
import helion.nn
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.registry import METRICS, MODELS
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.logging_utils.metric_suite import MetricSuite
from helion.training.train_config import TrainConfig
from helion.training.trainer import Trainer

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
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


def _find_cls(root_pkg: Any, class_name: str) -> type[Any]:
    """Find class_name inside root_pkg submodules."""
    for mod_info in pkgutil.walk_packages(root_pkg.__path__, root_pkg.__name__ + "."):
        module = importlib.import_module(mod_info.name)
        if hasattr(module, class_name):
            return getattr(module, class_name)
    raise LookupError(class_name)


def _create_packed_loader(
    root: Path,
    split: str,
    seed: int = 42,
    num_records: int = 24,
) -> PretrainLoader:
    """Create a deterministic tiny packed cache and return a PretrainLoader."""
    bpe_cls = _find_cls(helion.data, "BpeTrainer")
    packer_cls = _find_cls(helion.data, "TokenPacker")
    dataset_cls = _find_cls(helion.data, "PackedTokenDataset")

    samples = [
        "Open permissive English language modeling corpus text sample. " * 7,
        "def accumulate_gradients(step, norm): return norm / (step + 1)\n" * 7,
        "Given f(x) = x^2 + 2x + 1, we factor f(x) = (x + 1)^2 >= 0. " * 7,
    ]
    if "vocab_size" in inspect.signature(bpe_cls.__init__).parameters:
        trained = bpe_cls(vocab_size=544).train(samples)
    else:
        trained = bpe_cls().train(samples, vocab_size=544)
    tokenizer = trained[0] if isinstance(trained, tuple) else trained

    packer_params = inspect.signature(packer_cls.__init__).parameters
    packer_kwargs: dict[str, Any] = {"tokenizer": tokenizer}
    if "seq_len" in packer_params:
        packer_kwargs["seq_len"] = 16
    if "seed" in packer_params:
        packer_kwargs["seed"] = seed
    records = [
        {"text": samples[i % 3], "domain": ("english", "code", "math")[i % 3]}
        for i in range(num_records)
    ]
    packer_cls(**packer_kwargs).pack(records, output_dir=root, cache_key=split)
    return PretrainLoader(dataset_cls(root / split), batch_size=2, seed=seed)


def _create_tiny_helion_lm() -> nn.Module:
    """Build tiny deterministic HelionLM matching synthetic tokenizer vocab_size=544."""
    for pkg in (helion.nn, helion.losses):
        for mod_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(mod_info.name)
    raw = yaml.safe_load(Path("configs/models/helion_smoke.yaml").read_text(encoding="utf-8"))
    cfg = dict(raw["model"] if isinstance(raw.get("model"), dict) else raw)
    for key, val in _TINY_DIMS.items():
        if key in cfg:
            cfg[key] = val
    cls = MODELS.get("helion_lm")
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


def _assert_run_artifacts(ckpt_dir: Path) -> None:
    """Verify checkpoints, train.log, TensorBoard events, and diagnostic PNGs exist."""
    assert (ckpt_dir / "step_0000002.pt").is_file()
    assert (ckpt_dir / "step_0000004.pt").is_file()
    assert (ckpt_dir / "step_0000006.pt").is_file()
    assert (ckpt_dir / "latest.pt").is_file()
    assert len(list(ckpt_dir.glob("best_*.pt"))) >= 2

    train_log = ckpt_dir / "train.log"
    assert train_log.is_file() and train_log.stat().st_size > 0
    tb_files = list(ckpt_dir.rglob("events.out.tfevents.*"))
    assert len(tb_files) >= 1 and all(path.stat().st_size > 0 for path in tb_files)

    grad_pngs = list(ckpt_dir.rglob("*gradient_flow*.png"))
    curve_pngs = list(ckpt_dir.rglob("*training_curves*.png"))
    assert len(grad_pngs) >= 1 and grad_pngs[0].read_bytes().startswith(_PNG_SIGNATURE)
    assert len(curve_pngs) >= 1 and curve_pngs[0].read_bytes().startswith(_PNG_SIGNATURE)


def test_held_out_no_fp8_or_fp4_metrics_registered() -> None:
    """Requirement: §3 & §5 M4 — zero FP8/FP4 metrics exist in METRICS registry."""
    registered = METRICS.names()
    assert len(registered) >= 20
    for name in registered:
        lowered = name.lower()
        assert "fp8" not in lowered, f"Forbidden FP8 metric registered: {name}"
        assert "fp4" not in lowered, f"Forbidden FP4 metric registered: {name}"


def test_held_out_metric_suite_routing_and_unknown_metric_rejection() -> None:
    """Requirement: §5 M4 — MetricSuite enforces console vs TB flags and UnknownTypeError."""
    with pytest.raises(UnknownTypeError):
        MetricSuite([{"type": "nonexistent_metric_xyz", "log_console": True}])

    suite = MetricSuite(
        [
            {"type": "learning_rate", "log_console": True, "log_tensorboard": False},
            {"type": "perplexity", "log_console": False, "log_tensorboard": True},
            {"type": "tokens_seen", "log_console": False, "log_tensorboard": False},
        ]
    )
    try:
        suite.update({"lr": 5e-4, "loss": 2.0, "num_tokens": 32})
        console_scalars, tb_scalars = suite.collect(step=1)
        assert console_scalars == {"learning_rate": pytest.approx(5e-4, rel=1e-7)}
        assert tb_scalars == {"perplexity": pytest.approx(math.exp(2.0), rel=1e-6)}
    finally:
        suite.close()


def test_held_out_end_to_end_trainer_artifacts_and_resume(tmp_path: Path) -> None:
    """Requirement: §4 & §5 M4 — 6-step CPU fp32 run verifies repeated val, artifacts, resume."""
    torch.manual_seed(42)
    val_loader = _create_packed_loader(tmp_path / "packed", "val", seed=43, num_records=4)
    ckpt_dir = tmp_path / "m4_run"
    domains = {0: "english", 1: "code", 2: "math"}
    common: dict[str, Any] = {
        "precision": "fp32",
        "batch_size": 2,
        "eval_every_steps": 2,
        "save_every_steps": 2,
        "output_dir": str(ckpt_dir),
    }

    loader1 = _create_packed_loader(tmp_path / "packed", "train", seed=42)
    cfg1 = TrainConfig(**common, max_steps=4)
    lm1 = _create_tiny_helion_lm()
    res1 = Trainer(cfg1, lm1, loader1, val_loader, None, "cpu", domains).train()
    assert res1["final_step"] == 4 and len(res1["val_history"]) >= 2
    for val_item in res1["val_history"]:
        assert "val/loss" in val_item and math.isfinite(val_item["val/loss"])

    loader2 = _create_packed_loader(tmp_path / "packed2", "train", seed=42)
    cfg2 = TrainConfig(**common, max_steps=6, resume_from=str(ckpt_dir / "latest.pt"))
    lm2 = _create_tiny_helion_lm()
    res2 = Trainer(cfg2, lm2, loader2, val_loader, None, "cpu", domains).train()
    assert res2["final_step"] == 6 and len(res2["val_history"]) >= 1
    assert "val/loss" in res2["val_history"][0]
    _assert_run_artifacts(ckpt_dir)
