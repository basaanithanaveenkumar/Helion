"""Unit tests for ModelSummaryLogger parameter grouping, tied detection, and YAML logging."""

import torch.nn as nn
from loguru import logger

from helion.logging_utils.model_summary_logger import ModelSummaryLogger
from helion.training.engine.train_config import TrainConfig


def test_model_summary_logger_formats_table_and_tied_weights() -> None:
    """Groups params, detects tied storage, formats box table, and emits YAML hyperparameters."""

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.head = nn.Linear(4, 2, bias=False)
            self.head.weight.requires_grad = False
            self.tied = nn.Linear(4, 10, bias=False)
            self.tied.weight = self.embed.weight

    stub = _Stub()
    summary = ModelSummaryLogger.summarize_parameters(stub)
    assert summary["embed"] == (40, 0)
    assert summary["head"] == (0, 8)
    assert summary["tied"] == (40, 0)

    messages: list[str] = []
    hid = logger.add(messages.append, format="{message}")
    try:
        ModelSummaryLogger.log_startup(stub, TrainConfig(max_steps=123, pure_bf16=True))
    finally:
        logger.remove(hid)
    joined = "\n".join(messages)
    assert "max_steps: 123" in joined
    assert "pure_bf16: true" in joined
    assert "Model Parameter Summary" in joined
    assert "embed" in joined and "40" in joined
    assert "tied -> embed" in joined
    assert "TOTAL (uniq)" in joined and "│           40 │             8 │ 100.0% │" in joined


def _capture_records(fn: object) -> list[tuple[str, str]]:
    """Run callable while capturing (level_name, message) loguru records."""
    records: list[tuple[str, str]] = []
    hid = logger.add(lambda msg: records.append((msg.record["level"].name, msg.record["message"])))
    try:
        fn()  # type: ignore[operator]
    finally:
        logger.remove(hid)
    return records


def test_log_checkpoint_match_full_match_emits_info_no_warning() -> None:
    """Spec 2.9: full match logs INFO 'ALL 2/2 checkpoint weights matched' and zero WARNINGs."""
    summary = {
        "mode": "resume_from",
        "path": "/tmp/latest.pt",
        "matched": ["a.weight", "b.weight"],
        "missing": [],
        "shape_mismatch": [],
        "unexpected": [],
    }
    records = _capture_records(lambda: ModelSummaryLogger.log_checkpoint_match(summary))
    infos = [m for lvl, m in records if lvl == "INFO"]
    warns = [m for lvl, m in records if lvl == "WARNING"]
    assert any("ALL 2/2 checkpoint weights matched" in m for m in infos)
    assert warns == []


def test_log_checkpoint_match_stage2_partial_match_and_truncation() -> None:
    """Spec 2.9: 1008 matched + 117 missing logs INFO + WARNING with prefix, samples, (+97 more)."""
    matched = [f"trunk.layer_{i}.weight" for i in range(1008)]
    missing = [f"deepseek_mtp.stage.param_{i}.weight" for i in range(117)]
    summary = {
        "mode": "init_from",
        "path": "/tmp/stage1.pt",
        "matched": matched,
        "missing": missing,
        "shape_mismatch": [],
        "unexpected": [],
    }
    records = _capture_records(lambda: ModelSummaryLogger.log_checkpoint_match(summary))
    infos = [m for lvl, m in records if lvl == "INFO"]
    warns = [m for lvl, m in records if lvl == "WARNING"]
    assert any("ALL 1008/1008 checkpoint weights matched" in m for m in infos)
    warn_text = "\n".join(warns)
    assert "117" in warn_text
    assert "deepseek_mtp" in warn_text
    assert "deepseek_mtp.stage.param_0.weight" in warn_text
    assert "... (+97 more)" in warn_text


def test_log_checkpoint_match_unmatched_checkpoint_weights_warns() -> None:
    """Spec 2.9: unexpected/shape_mismatch emits UNMATCHED WARNING and omits ALL matched INFO."""
    summary = {
        "mode": "init_from",
        "path": "/tmp/other.pt",
        "matched": ["embed.weight"],
        "missing": [],
        "shape_mismatch": ["lm_head.weight"],
        "unexpected": ["old_head.proj.weight", "old_head.norm.weight"],
    }
    records = _capture_records(lambda: ModelSummaryLogger.log_checkpoint_match(summary))
    infos = [m for lvl, m in records if lvl == "INFO"]
    warns = [m for lvl, m in records if lvl == "WARNING"]
    assert not any("checkpoint weights matched" in m for m in infos)
    warn_text = "\n".join(warns)
    assert "UNMATCHED CHECKPOINT WEIGHTS DETECTED!" in warn_text
    assert "old_head" in warn_text
    assert "old_head.proj.weight" in warn_text
    assert "lm_head" in warn_text
    assert "lm_head.weight" in warn_text


def test_trainer_logs_checkpoint_match_strictly_after_model_summary(
    tmp_path: object, monkeypatch: object
) -> None:
    """Spec 2.9: Trainer.train() logs Checkpoint weight check after Model Parameter Summary."""
    from pathlib import Path
    from typing import Any

    import torch

    from helion.core.nodes.graph_module import GraphModule
    from helion.training.engine.hf_sync_config import HfSyncConfig
    from helion.training.engine.trainer import Trainer

    monkeypatch.setattr(  # type: ignore[attr-defined]
        "helion.training.engine.trainer.configure_logging", lambda *_a, **_kw: None
    )

    root = Path(str(tmp_path))

    def _tiny_graph(with_extra: bool) -> GraphModule:
        nodes: dict[str, Any] = {
            "embed": {
                "type": "token_embedding_block",
                "vocab_size": 16,
                "model_dim": 8,
                "inputs": {"token_ids": "input_ids"},
            },
            "lm_head": {
                "type": "causal_lm_head",
                "model_dim": 8,
                "vocab_size": 16,
                "tie_embeddings": False,
                "use_norm": with_extra,
                "inputs": {"hidden_states": "embed.tokens"},
            },
        }
        spec: dict[str, Any] = {
            "inputs": {"input_ids": {"shape": ["B", "T"], "dtype": "int64"}},
            "nodes": nodes,
            "outputs": {
                "logits": {"from": "lm_head.logits", "shape": ["B", "T", 16], "dtype": "floating"}
            },
        }
        return GraphModule(spec, level="model", attach_hooks=False)

    class _MiniLoader:
        dataset = None
        last_wait_seconds = 0.0

        def __init__(self) -> None:
            torch.manual_seed(0)
            self._batches = [
                {
                    "input_ids": torch.randint(0, 16, (2, 4)),
                    "labels": torch.randint(0, 16, (2, 4)),
                    "loss_mask": torch.ones((2, 4), dtype=torch.float32),
                }
                for _ in range(3)
            ]

        def set_epoch(self, epoch: int) -> None:
            pass

        def state_dict(self) -> dict[str, int]:
            return {"epoch": 0, "step": 0}

        def load_state_dict(self, state: dict[str, Any]) -> None:
            pass

        def __len__(self) -> int:
            return len(self._batches)

        def __iter__(self) -> Any:
            return iter(self._batches)

    # 1. init_from with a new unmatched parameter (lm_head.norm.weight).
    base_ckpt = root / "base.pt"
    torch.save(_tiny_graph(with_extra=False).state_dict(), base_ckpt)
    out_init = root / "run_init"
    cfg_init = TrainConfig(
        precision="fp32",
        max_steps=1,
        batch_size=2,
        seq_len=4,
        output_dir=str(out_init),
        init_from=str(base_ckpt),
        save_every_steps=1,
        strict_grad_flow=False,
        hf_sync=HfSyncConfig(enabled=False),
    )
    trainer_init = Trainer(cfg_init, _tiny_graph(with_extra=True), _MiniLoader(), device="cpu")  # type: ignore[arg-type]
    rec_init = _capture_records(trainer_init.train)
    msgs_init = [m for _, m in rec_init]
    idx_summary = next(i for i, m in enumerate(msgs_init) if "Model Parameter Summary" in m)
    idx_ckpt = next(i for i, m in enumerate(msgs_init) if "Checkpoint weight check" in m)
    assert idx_ckpt > idx_summary

    # 2. resume_from (full match) from the checkpoint saved above.
    cfg_resume = TrainConfig(
        precision="fp32",
        max_steps=2,
        batch_size=2,
        seq_len=4,
        output_dir=str(out_init),
        resume_from=str(out_init / "latest.pt"),
        strict_grad_flow=False,
        hf_sync=HfSyncConfig(enabled=False),
    )
    trainer_res = Trainer(cfg_resume, _tiny_graph(with_extra=True), _MiniLoader(), device="cpu")  # type: ignore[arg-type]
    rec_res = _capture_records(trainer_res.train)
    msgs_res = [m for _, m in rec_res]
    idx_summary_r = next(i for i, m in enumerate(msgs_res) if "Model Parameter Summary" in m)
    idx_ckpt_r = next(i for i, m in enumerate(msgs_res) if "Checkpoint weight check" in m)
    assert idx_ckpt_r > idx_summary_r
