"""Unit and integration tests for ``RunConfigSnapshotter``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml
from loguru import logger

from helion.training.engine.run_config_snapshotter import RunConfigSnapshotter
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


class _TinyLm(nn.Module):
    """Minimal language model with both trainable and frozen parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)
        self.frozen = nn.Parameter(torch.zeros(4), requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.lm_head(self.embed(input_ids))}


class _StubLoader:
    """Minimal deterministic loader for Trainer integration tests."""

    def __init__(self) -> None:
        self.last_wait_seconds = 0.0
        self.dataset = type("_Ds", (), {"manifest": None})()

    def __iter__(self):
        while True:
            x = torch.randint(0, 16, (1, 4))
            yield {"input_ids": x, "labels": x, "num_bytes": torch.tensor([4])}

    def state_dict(self) -> dict[str, int]:
        return {"epoch": 0, "step": 0}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def set_epoch(self, epoch: int) -> None:
        return None


def test_full_config_yaml_round_trip(tmp_path: Path) -> None:
    """Snapshot writes valid YAML with training, model, data, metrics, logging, and runtime."""
    cfg = TrainConfig(
        precision="fp32",
        batch_size=2,
        grad_accum_steps=3,
        seq_len=16,
        model_config_path="configs/models/helion_7b/dense_looped_k1_8.yaml",
        data_mix_config="configs/data/mixes/wsd_pretrain.yaml",
        metrics_config="configs/metrics/pretrain.yaml",
        output_dir=str(tmp_path / "run"),
    )
    model = _TinyLm()
    snapshotter = RunConfigSnapshotter(
        output_dir=tmp_path / "run",
        config=cfg,
        model=model,
        device=torch.device("cpu"),
        total_steps=42,
        domain_names={0: "web", 1: "code"},
        dataset_unique_tokens=123_456,
    )

    out_path = snapshotter.write()
    assert out_path == tmp_path / "run" / "full_config.yaml"
    assert out_path.is_file()
    assert not out_path.with_suffix(".yaml.tmp").exists()

    loaded = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert set(loaded.keys()) == {"training", "model", "data", "metrics", "logging", "runtime"}

    assert loaded["training"]["batch_size"] == 2
    assert loaded["model"]["source_path"] == "configs/models/helion_7b/dense_looped_k1_8.yaml"
    assert isinstance(loaded["model"]["config"], dict)
    summary = loaded["model"]["parameter_summary"]
    assert summary["total_trainable"] == 16 * 8 + 8 * 16
    assert summary["total_non_trainable"] == 4
    assert summary["total_unique"] == summary["total_trainable"] + summary["total_non_trainable"]
    assert isinstance(summary["modules"], dict) and len(summary["modules"]) > 0

    data = loaded["data"]
    assert data["source_path"] == "configs/data/mixes/wsd_pretrain.yaml"
    assert isinstance(data["config"], dict)
    assert data["tokens_per_step"] == 2 * 3 * 16
    assert data["dataset_unique_tokens"] == 123_456
    assert data["domain_names"] == {0: "web", 1: "code"}

    assert loaded["metrics"]["source_path"] == "configs/metrics/pretrain.yaml"
    assert isinstance(loaded["metrics"]["config"], dict)
    assert loaded["logging"] == {"source_path": None, "config": None}

    runtime = loaded["runtime"]
    assert runtime["device"] == "cpu"
    assert runtime["total_steps"] == 42
    assert "git_commit" in runtime
    assert "git_branch" in runtime
    assert isinstance(runtime["saved_at_utc"], str) and "T" in runtime["saved_at_utc"]


def test_dataset_mode_resolves_mix_path(tmp_path: Path) -> None:
    """Setting ``dataset_mode`` resolves ``data.source_path`` to the mode's mix YAML."""
    cfg = TrainConfig(dataset_mode="smoke_pretrain", output_dir=str(tmp_path))
    snapshotter = RunConfigSnapshotter(tmp_path, cfg, _TinyLm(), torch.device("cpu"))
    payload = snapshotter.build_payload()
    assert payload["data"]["source_path"] == "configs/data/mixes/smoke_pretrain.yaml"
    assert payload["data"]["dataset_mode"] == "smoke_pretrain"


def test_missing_referenced_configs_handled_gracefully(tmp_path: Path) -> None:
    """Non-existent config paths produce ``config: None`` without raising."""
    cfg = TrainConfig(
        model_config_path=str(tmp_path / "missing_model.yaml"),
        data_mix_config=str(tmp_path / "missing_mix.yaml"),
        metrics_config=str(tmp_path / "missing_metrics.yaml"),
        output_dir=str(tmp_path),
    )
    snapshotter = RunConfigSnapshotter(
        tmp_path,
        cfg,
        _TinyLm(),
        torch.device("cpu"),
        logging_config_path=tmp_path / "missing_logging.yaml",
    )
    payload = snapshotter.build_payload()
    assert payload["model"]["config"] is None
    assert payload["data"]["config"] is None
    assert payload["metrics"]["config"] is None
    assert payload["logging"]["config"] is None


def test_invalid_yaml_logs_warning_and_returns_none(tmp_path: Path) -> None:
    """Unparseable YAML logs a warning and stores ``config: None`` without crashing."""
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("key: [unclosed\n", encoding="utf-8")

    warnings: list[str] = []
    sink_id = logger.add(warnings.append, level="WARNING")
    try:
        cfg = TrainConfig(model_config_path=str(bad_yaml), output_dir=str(tmp_path))
        snapshotter = RunConfigSnapshotter(tmp_path, cfg, _TinyLm(), torch.device("cpu"))
        payload = snapshotter.build_payload()
    finally:
        logger.remove(sink_id)

    assert payload["model"]["config"] is None
    assert any("Failed to parse config YAML" in msg for msg in warnings)


def test_trainer_writes_full_config_and_pushes_configs_async(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Trainer.train()`` writes ``full_config.yaml`` and invokes ``push_configs_async()``."""
    out_dir = tmp_path / "trainer_run"
    cfg = TrainConfig(
        precision="fp32",
        max_steps=1,
        save_every_steps=100,
        eval_every_steps=100,
        batch_size=1,
        grad_accum_steps=1,
        seq_len=4,
        strict_grad_flow=False,
        output_dir=str(out_dir),
    )
    trainer = Trainer(cfg, _TinyLm(), _StubLoader(), device="cpu")
    pushed: list[bool] = []
    monkeypatch.setattr(
        trainer.hf_syncer, "push_configs_async", lambda: (pushed.append(True) or True)
    )

    trainer.train()

    snapshot_path = out_dir / "full_config.yaml"
    assert snapshot_path.is_file()
    assert not snapshot_path.with_suffix(".yaml.tmp").exists()
    assert pushed == [True]
