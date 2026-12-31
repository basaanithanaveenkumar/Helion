"""CLI tests for helion-train entry point (docs/specs/llm_pretrain.md §4 & §5 M4)."""

import importlib
import inspect
import pkgutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from loguru import logger

import helion.data
from helion.cli import train as train_cli
from helion.cli.train import main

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
    model_yaml = tmp_path / "tiny_model.yaml"
    model_yaml.write_text(yaml.safe_dump(dict(_TINY_LM_CFG)), encoding="utf-8")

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


def test_cli_train_rolling_mode_warns_and_skips_empty_val_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: rolling mode with empty val_cache_dir warns and sets val_loader=None."""
    model_yaml = tmp_path / "tiny_model.yaml"
    model_yaml.write_text(yaml.safe_dump(dict(_TINY_LM_CFG)), encoding="utf-8")
    empty_val_dir = tmp_path / "empty_val"
    empty_val_dir.mkdir()
    out_dir = tmp_path / "rolling_out"
    train_yaml = tmp_path / "rolling_train.yaml"
    train_yaml.write_text(
        yaml.safe_dump(
            {
                "precision": "fp32",
                "max_steps": 1,
                "batch_size": 2,
                "output_dir": str(out_dir),
                "model_config": str(model_yaml),
                "use_rolling_cache": True,
                "auto_resume": False,
                "auto_resume_from_hf": False,
                "train_cache_dir": str(tmp_path / "rolling_train_cache"),
                "val_cache_dir": str(empty_val_dir),
            }
        ),
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def train(self) -> dict[str, Any]:
            return {"final_step": 0, "ckpt_dir": str(out_dir)}

    def _forbid_packed_dataset(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("PackedTokenDataset must not open val_cache_dir without manifest.json")

    monkeypatch.setattr(
        train_cli, "_build_rolling_train_loader", lambda _cfg: (object(), None, None)
    )
    monkeypatch.setattr(train_cli, "PackedTokenDataset", _forbid_packed_dataset)
    monkeypatch.setattr(train_cli, "Trainer", _FakeTrainer)

    messages: list[tuple[str, str]] = []
    hid = logger.add(lambda msg: messages.append((msg.record["level"].name, msg.record["message"])))
    try:
        rc = train_cli._run_train_cli(["--config", str(train_yaml)])
    finally:
        logger.remove(hid)

    assert rc == 0
    assert captured["val_loader"] is None
    warnings = [msg for lvl, msg in messages if lvl == "WARNING"]
    assert any("manifest.json" in msg and str(empty_val_dir) in msg for msg in warnings)


def test_run_rolling_producer_passes_eos_id_and_aligns_interleave_unit_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.12: _run_rolling_producer passes eos_id and bumps interleave_unit_tokens to +1."""
    mix_yaml = tmp_path / "weighted_mix.yaml"
    mix_yaml.write_text(
        yaml.safe_dump({"mode": "weighted", "interleave_unit_tokens": 16}),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "rolling_cache"
    cache_dir.mkdir()

    class _FakeTokenizer:
        special_tokens = SimpleNamespace(eos_id=50256, pad_id=50257)

        def encode(self, text: str) -> list[int]:
            return [1, 2]

        def encode_batch(self, texts: list[str]) -> list[list[int]]:
            return [[1, 2] for _ in texts]

    streamers: list[Any] = []

    class _FakeStreamer:
        def __init__(self, _path: str) -> None:
            self.interleave_unit_tokens = 16
            self.seen_phase1_unit: int | None = None
            self.seen_phase2_unit: int | None = None
            streamers.append(self)

        def build_sources(self, split: str = "train") -> list[str]:
            self.seen_phase1_unit = self.interleave_unit_tokens
            return [f"phase1:{split}"]

        def build_cooldown_sources(self) -> list[str]:
            self.seen_phase2_unit = self.interleave_unit_tokens
            return ["phase2:cooldown"]

    produce_calls: list[dict[str, Any]] = []

    class _FakeProducer:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def produce(
            self,
            sources: Any,
            encode_fn: Any,
            eos_id: int | None = None,
            stop_event: Any = None,
            encode_batch_fn: Any = None,
        ) -> None:
            produce_calls.append(
                {
                    "sources": sources,
                    "eos_id": eos_id,
                    "encode_fn": encode_fn,
                    "encode_batch_fn": encode_batch_fn,
                }
            )

    monkeypatch.setattr(
        train_cli.HelionTokenizer, "load", staticmethod(lambda _p: _FakeTokenizer())
    )
    monkeypatch.setattr(train_cli, "WeightedDatasetStreamer", _FakeStreamer)
    monkeypatch.setattr(train_cli, "RollingProducer", _FakeProducer)

    stop_event = threading.Event()
    train_cli._run_rolling_producer(
        tokenizer_path=str(tmp_path / "tokenizer.json"),
        data_mix_config=str(mix_yaml),
        cache_dir=str(cache_dir),
        budget_gb=1.0,
        shard_tokens=1024,
        poll_seconds=0.01,
        seed=42,
        stop_event=stop_event,  # type: ignore[arg-type]
        seq_len=16,
    )

    assert len(streamers) == 1
    assert streamers[0].interleave_unit_tokens == 17
    assert streamers[0].seen_phase1_unit == 17
    assert streamers[0].seen_phase2_unit == 17
    assert len(produce_calls) == 2
    assert produce_calls[0]["sources"] == ["phase1:train"]
    assert produce_calls[1]["sources"] == ["phase2:cooldown"]
    assert all(call["eos_id"] == 50256 for call in produce_calls)
    assert (cache_dir / "phase1.done").is_file()


def test_load_train_config_7b_mtp_elr_looped_moe_has_8gb_rolling_budget() -> None:
    """Spec 2.13: Stage 2 7B elr_looped_moe recipe loads with rolling_budget_gb == 8.0."""
    cfg_path = (
        "configs/training/pretrain/helion_7b_mtp/"
        "dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml"
    )
    cfg = train_cli._load_train_config(cfg_path)
    assert cfg.use_rolling_cache is True
    assert cfg.rolling_budget_gb == 8.0
