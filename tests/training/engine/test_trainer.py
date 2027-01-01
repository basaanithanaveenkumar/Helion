"""Integration tests for Helion pretraining Trainer (docs/specs/llm_pretrain.md §4 & §5 M4)."""

import importlib
import inspect
import math
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import helion.data
import helion.losses
import helion.metrics.diagnostics  # noqa: F401
import helion.metrics.performance  # noqa: F401
import helion.metrics.quality  # noqa: F401
import helion.nn
from helion.core.errors.gradient_flow_error import GradientFlowError
from helion.core.registry import MODELS
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.logging_utils.metric_suite import MetricSuite
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.engine.hf_sync_config import HfSyncConfig
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


def _discover_class(root_pkg: Any, class_name: str) -> type[Any]:
    """Locate a class by exact name inside root_pkg submodules."""
    for mod_info in pkgutil.walk_packages(root_pkg.__path__, root_pkg.__name__ + "."):
        module = importlib.import_module(mod_info.name)
        if hasattr(module, class_name):
            candidate = getattr(module, class_name)
            if isinstance(candidate, type):
                return candidate
    raise LookupError(f"Could not find {class_name} in {root_pkg.__name__}")


def _build_synthetic_loader(
    base_dir: Path,
    name: str,
    num_records: int = 18,
    batch_size: int = 2,
) -> PretrainLoader:
    """Create a tiny packed token cache on disk and return a PretrainLoader."""
    bpe_cls = _discover_class(helion.data, "BpeTrainer")
    packer_cls = _discover_class(helion.data, "TokenPacker")
    dataset_cls = _discover_class(helion.data, "PackedTokenDataset")

    corpus = [
        "The quick brown fox jumps over the lazy dog in plain English prose. " * 6,
        "def compute_sum(alpha, beta): return alpha + beta * 2\n" * 6,
        "Theorem: for integers m and n, (m + n)^2 = m^2 + 2*m*n + n^2. " * 6,
    ]
    if "vocab_size" in inspect.signature(bpe_cls.__init__).parameters:
        trained = bpe_cls(vocab_size=544).train(corpus)
    else:
        trained = bpe_cls().train(corpus, vocab_size=544)
    tokenizer = trained[0] if isinstance(trained, tuple) else trained

    packer_params = inspect.signature(packer_cls.__init__).parameters
    packer_kwargs: dict[str, Any] = {"tokenizer": tokenizer}
    if "seq_len" in packer_params:
        packer_kwargs["seq_len"] = 16
    if "seed" in packer_params:
        packer_kwargs["seed"] = 42
    records = [
        {"text": corpus[idx % 3], "domain": ("english", "code", "math")[idx % 3]}
        for idx in range(num_records)
    ]
    packer_cls(**packer_kwargs).pack(records, output_dir=base_dir, cache_key=name)
    return PretrainLoader(dataset_cls(base_dir / name), batch_size=batch_size, seed=42)


def _build_tiny_lm(vocab_size: int = 544, **overrides: Any) -> nn.Module:
    """Instantiate a tiny HelionLM compatible with synthetic packed tokens."""
    for pkg in (helion.nn, helion.losses):
        for mod_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(mod_info.name)
    cfg: dict[str, Any] = {
        "type": "helion_lm",
        "vocab_size": vocab_size,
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
    cfg.update(overrides)
    cls = MODELS.get("helion_lm")
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


def test_trainer_repeated_validations_and_exact_resume(tmp_path: Path) -> None:
    """Requirement: M4 Trainer — runs repeated validations across ticks and resumes step count."""
    torch.manual_seed(42)
    train_loader = _build_synthetic_loader(tmp_path / "cache", "train", num_records=18)
    # Small val_loader (4 records) exhausts completely on every eval tick, testing re-iteration.
    val_loader = _build_synthetic_loader(tmp_path / "cache", "val", num_records=4)
    out_dir = tmp_path / "run_out"
    base_opts: dict[str, Any] = {
        "precision": "fp32",
        "batch_size": 2,
        "eval_every_steps": 2,
        "output_dir": str(out_dir),
    }

    suite = MetricSuite([{"type": "perplexity", "log_console": True, "log_tensorboard": True}])
    cfg_first = TrainConfig(**base_opts, max_steps=4, save_every_steps=4)
    lm_first = _build_tiny_lm()
    first_res = Trainer(cfg_first, lm_first, train_loader, val_loader, suite, "cpu").train()
    assert first_res["final_step"] == 4
    assert len(first_res["loss_history"]) == 4
    assert len(first_res["val_history"]) >= 2
    for val_metrics in first_res["val_history"]:
        assert "val/loss" in val_metrics and math.isfinite(val_metrics["val/loss"])

    cfg_resume = TrainConfig(
        **base_opts,
        max_steps=6,
        save_every_steps=6,
        resume_from=str(out_dir / "latest.pt"),
    )
    next_loader = _build_synthetic_loader(tmp_path / "cache2", "train", num_records=18)
    resumed = Trainer(cfg_resume, _build_tiny_lm(), next_loader, val_loader, device="cpu").train()
    assert resumed["final_step"] == 6
    assert len(resumed["val_history"]) >= 1 and "val/loss" in resumed["val_history"][0]


def test_trainer_moe_active_updates_router_biases_and_logs_expert_load(tmp_path: Path) -> None:
    """Requirement: §5 M3/M4 — MoE Trainer updates router biases, moe_aux_coeff, expert_load."""
    torch.manual_seed(42)
    train_loader = _build_synthetic_loader(tmp_path / "moe_cache", "train", batch_size=4)
    moe_model = _build_tiny_lm(use_moe=True, num_layers=2, first_k_dense_layers=1)
    bias_before = {
        name: buf.detach().clone()
        for name, buf in moe_model.named_buffers()
        if "expert_bias" in name
    }
    assert len(bias_before) == 1

    cfg = TrainConfig(
        precision="fp32",
        max_steps=3,
        batch_size=4,
        moe_aux_coeff=0.02,
        router_bias_rate=0.05,
        save_every_steps=3,
        output_dir=str(tmp_path / "moe_out"),
        strict_grad_flow=False,
    )
    suite = MetricSuite(
        [{"type": "expert_load", "log_console": True, "log_tensorboard": True, "every_n_steps": 1}]
    )
    res = Trainer(cfg, moe_model, train_loader, metric_suite=suite, device="cpu").train()
    assert res["final_step"] == 3 and all(math.isfinite(val) for val in res["loss_history"])
    for name, before_buf in bias_before.items():
        after_buf = dict(moe_model.named_buffers())[name]
        assert not torch.allclose(before_buf, after_buf)
    log_text = (tmp_path / "moe_out" / "train.log").read_text(encoding="utf-8")
    assert "expert_load/imbalance" in log_text


def test_trainer_strict_grad_flow_catches_orphan_parameter(tmp_path: Path) -> None:
    """Requirement: M4 Trainer — strict_grad_flow=True raises GradientFlowError on orphan param."""
    torch.manual_seed(42)
    train_loader = _build_synthetic_loader(tmp_path / "cache_bad", "train")
    model = _build_tiny_lm()
    model.orphan_weight = nn.Parameter(torch.ones(4))
    cfg = TrainConfig(
        precision="fp32",
        max_steps=1,
        batch_size=2,
        output_dir=str(tmp_path / "bad_out"),
        strict_grad_flow=True,
    )
    with pytest.raises(GradientFlowError):
        Trainer(config=cfg, model=model, train_loader=train_loader, device="cpu").train()


def test_trainer_pure_bf16_casts_weights_and_validates_precision(tmp_path: Path) -> None:
    """pure_bf16=True casts model weights to bfloat16 and rejects non-bf16 precision."""
    train_loader = _build_synthetic_loader(tmp_path / "bf16_cache", "train")
    bad_cfg = TrainConfig(
        precision="fp32", pure_bf16=True, max_steps=1, output_dir=str(tmp_path / "bad_bf16")
    )
    with pytest.raises(ValueError, match="pure_bf16=True requires precision='bf16'"):
        Trainer(config=bad_cfg, model=_build_tiny_lm(), train_loader=train_loader, device="cpu")

    ok_cfg = TrainConfig(
        precision="bf16", pure_bf16=True, max_steps=1, output_dir=str(tmp_path / "ok_bf16")
    )
    trainer = Trainer(
        config=ok_cfg, model=_build_tiny_lm(), train_loader=train_loader, device="cpu"
    )
    assert all(p.dtype == torch.bfloat16 for p in trainer.model.parameters())


def test_trainer_streaming_epoch_with_null_max_steps_runs_to_eof(tmp_path: Path) -> None:
    """Streaming loader without __len__ runs until EOF when max_steps=None and num_epochs=1."""
    batches = [
        {
            "input_ids": torch.randint(0, 544, (2, 8)),
            "labels": torch.randint(0, 544, (2, 8)),
        }
        for _ in range(3)
    ]

    class _StreamingStub:
        def __init__(self) -> None:
            self.dataset = None
            self.last_wait_seconds = 0.0
            self.epoch = 0

        def __iter__(self) -> Any:
            return iter(batches)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def state_dict(self) -> dict[str, int]:
            return {"epoch": self.epoch}

    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        batch_size=2,
        output_dir=str(tmp_path / "stream_out"),
        use_mixed_depth_loops=True,
    )
    res = Trainer(
        config=cfg, model=_build_tiny_lm(), train_loader=_StreamingStub(), device="cpu"  # type: ignore[arg-type]
    ).train()
    assert res["final_step"] == 3


def test_trainer_wsd_cooldown_triggers_on_remaining_tokens_and_resumes(tmp_path: Path) -> None:
    """Cooldown triggers only when remaining tokens <= threshold and preserves state on resume."""

    class _DatasetStub:
        def __init__(self, remaining: int | None) -> None:
            self.remaining = remaining

        def remaining_unconsumed_tokens(self, _consumed_steps: int) -> int | None:
            return self.remaining

    class _StreamStub:
        def __init__(self, remaining: int | None) -> None:
            self.dataset = _DatasetStub(remaining)

    cfg = TrainConfig(
        precision="fp32",
        max_steps=None,
        num_epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        seq_len=8,
        cooldown_steps=4,
        output_dir=str(tmp_path / "cd_out"),
    )
    # threshold = 4 * 2 * 1 * 8 = 64 tokens
    trainer = Trainer(
        config=cfg, model=_build_tiny_lm(), train_loader=_StreamStub(200), device="cpu"  # type: ignore[arg-type]
    )
    trainer._maybe_trigger_cooldown(step=10)
    assert trainer.scheduler.cooldown_start is None

    trainer.train_loader.dataset.remaining = 64  # type: ignore[attr-defined]
    trainer._maybe_trigger_cooldown(step=11)
    assert trainer.scheduler.cooldown_start == 10
    assert trainer.scheduler.cooldown_steps == 4

    saved = trainer.scheduler.state_dict()
    resumed = Trainer(
        config=cfg, model=_build_tiny_lm(), train_loader=_StreamStub(16), device="cpu"  # type: ignore[arg-type]
    )
    resumed.scheduler.load_state_dict(saved)
    resumed._maybe_trigger_cooldown(step=13)
    assert resumed.scheduler.cooldown_start == 10
    assert resumed._cooldown_started is True


def test_trainer_infers_domain_names_from_val_loader_when_train_has_none(tmp_path: Path) -> None:
    """Spec 2.11: Trainer.__init__ falls back to val_loader manifest when train_loader has none."""

    class _RollingDatasetStub:
        manifest = None

    class _RollingLoaderStub:
        dataset = _RollingDatasetStub()

    class _ValDatasetStub:
        manifest = {"domain_map": {"english": 0, "code": 1, "math": 2}}

    class _ValLoaderStub:
        dataset = _ValDatasetStub()

    cfg = TrainConfig(precision="fp32", max_steps=1, output_dir=str(tmp_path / "domain_out"))
    trainer = Trainer(
        config=cfg,
        model=_build_tiny_lm(),
        train_loader=_RollingLoaderStub(),  # type: ignore[arg-type]
        val_loader=_ValLoaderStub(),  # type: ignore[arg-type]
        device="cpu",
    )
    expected = {0: "english", 1: "code", 2: "math"}
    assert trainer.domain_names == expected
    assert trainer.step_runner.domain_names == expected


def test_trainer_init_from_checkpoint_passes_cpu_map_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: Trainer._init_from_checkpoint loads weights with map_location='cpu'."""

    class _LoaderStub:
        dataset = None

    captured: dict[str, Any] = {}

    def _spy_load_from_file(
        model: nn.Module, path: str | Path, map_location: str = "cpu"
    ) -> dict[str, list[str]]:
        captured["model"] = model
        captured["path"] = path
        captured["map_location"] = map_location
        return {
            "matched": sorted(model.state_dict().keys()),
            "missing": [],
            "shape_mismatch": [],
            "unexpected": [],
        }

    monkeypatch.setattr(
        PartialCheckpointLoader, "load_from_file", staticmethod(_spy_load_from_file)
    )
    cfg = TrainConfig(precision="fp32", max_steps=1, output_dir=str(tmp_path / "init_cpu_out"))
    trainer = Trainer(
        config=cfg,
        model=nn.Linear(4, 4),
        train_loader=_LoaderStub(),  # type: ignore[arg-type]
        device="cpu",
    )
    ckpt_path = tmp_path / "seed.pt"
    trainer._init_from_checkpoint(ckpt_path)

    assert captured["model"] is trainer.model
    assert captured["path"] == ckpt_path
    assert captured["map_location"] == "cpu"
    assert trainer._checkpoint_load_summary is not None
    assert trainer._checkpoint_load_summary["mode"] == "init_from"


@pytest.mark.parametrize("push_on_save", [True, False])
def test_trainer_scheduled_save_respects_hf_push_on_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    push_on_save: bool,
) -> None:
    """Spec: scheduled saves trigger hf_syncer.trigger_push iff hf_sync.push_on_save is True."""
    torch.manual_seed(42)
    train_loader = _build_synthetic_loader(tmp_path / f"cache_{push_on_save}", "train")
    cfg = TrainConfig(
        precision="fp32",
        max_steps=2,
        batch_size=2,
        save_every_steps=1,
        output_dir=str(tmp_path / f"out_{push_on_save}"),
        hf_sync=HfSyncConfig(
            enabled=True,
            repo_id="org/helion",
            push_on_save=push_on_save,
        ),
    )
    trainer = Trainer(config=cfg, model=_build_tiny_lm(), train_loader=train_loader, device="cpu")
    push_calls: list[bool] = []
    monkeypatch.setattr(trainer.hf_syncer, "start", lambda: True)
    monkeypatch.setattr(trainer.hf_syncer, "push_configs_async", lambda: True)
    monkeypatch.setattr(trainer.hf_syncer, "stop", lambda final_push=True: None)
    monkeypatch.setattr(
        trainer.hf_syncer,
        "trigger_push",
        lambda: push_calls.append(True) or True,
    )

    trainer.train()

    if push_on_save:
        assert len(push_calls) >= 2
    else:
        assert push_calls == []
