"""Integration tests for DeepSeek-V3 MTP configs, 7B loading, Trainer, and Validator."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.evaluation.validator import Validator
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.engine.compile_targets import CompileTargets
from helion.training.engine.hf_sync_config import HfSyncConfig
from helion.training.engine.new_param_warmup_scheduler import NewParamWarmupScheduler
from helion.training.engine.step_runner import StepRunner
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer
from helion.training.optimizers.muon_8bit_builder import Muon8BitBuilder
from helion.training.schedules.warmup_cosine import WarmupCosine

_REPO = Path(__file__).resolve().parents[3]
_BASE_7B = _REPO / "configs/models/helion_7b/dense_looped_k1_8.yaml"
_MTP_7B_MODELS = (
    _REPO / "configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_chained.yaml",
    _REPO / "configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_looped.yaml",
)
_MTP_7B_TRAINS = (
    _REPO
    / "configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_chained.yaml",
    _REPO
    / "configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_looped.yaml",
)


def _expand_yaml(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and expand a Section 9 sequential YAML model config."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)
    GraphValidator(blocks).validate(spec, level="model", node_path="model")
    return spec, blocks


def _tiny_model(with_mtp: bool, share_weights: bool = False) -> GraphModule:
    """Build a tiny CPU GraphModule with identical trunk keys (optional deepseek_mtp_head)."""
    nodes: dict[str, Any] = {
        "embed": {
            "type": "token_embedding_block",
            "vocab_size": 32,
            "model_dim": 16,
            "inputs": {"token_ids": "token_ids"},
        },
        "norm": {
            "type": "output_norm",
            "model_dim": 16,
            "eps": 1e-6,
            "inputs": {"tokens": "embed.tokens"},
        },
    }
    outputs: dict[str, Any] = {
        "logits": {"from": "lm_head.logits", "shape": ["B", "T", 32], "dtype": "floating"}
    }
    if with_mtp:
        nodes["mtp"] = {
            "type": "deepseek_mtp_head",
            "model_dim": 16,
            "num_heads": 2,
            "num_kv_heads": 2,
            "ffn_hidden_dim": 32,
            "num_offsets": 2,
            "share_weights": share_weights,
            "max_seq_len": 32,
            "flash_attention": "off",
            "inputs": {"hidden_states": "norm.tokens", "token_embeddings": "embed.tokens"},
        }
        outputs["mtp_hidden_states"] = {
            "from": "mtp.mtp_hidden_states",
            "shape": ["B", "T", 16],
            "dtype": "floating",
        }
    nodes["lm_head"] = {
        "type": "causal_lm_head",
        "model_dim": 16,
        "vocab_size": 32,
        "tie_embeddings": False,
        "inputs": {"hidden_states": "norm.tokens"},
    }
    spec = {
        "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
        "nodes": nodes,
        "outputs": outputs,
    }
    return GraphModule(spec, level="model", attach_hooks=False)


class _DummyLoader:
    """Minimal deterministic iterable loader yielding packed batches for CPU Trainer tests."""

    def __init__(self, num_batches: int = 8, batch_size: int = 2, seq_len: int = 8) -> None:
        self.dataset = None
        self._epoch = 0
        self.last_wait_seconds = 0.0
        torch.manual_seed(3)
        self._batches = [
            {
                "input_ids": torch.randint(0, 32, (batch_size, seq_len)),
                "labels": torch.randint(0, 32, (batch_size, seq_len)),
                "loss_mask": torch.ones((batch_size, seq_len), dtype=torch.float32),
            }
            for _ in range(num_batches)
        ]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self._epoch, "step": 0}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._epoch = int(state.get("epoch", 0))

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self) -> Any:
        return iter(self._batches)


@pytest.mark.parametrize("model_path", _MTP_7B_MODELS)
def test_7b_mtp_model_configs_expand_and_load_1008_base_keys(model_path: Path) -> None:
    """Req 5: Both 7B MTP YAMLs validate and load 1,008/1,008 base checkpoint keys on meta."""
    base_spec, base_blocks = _expand_yaml(_BASE_7B)
    mtp_spec, mtp_blocks = _expand_yaml(model_path)
    with torch.device("meta"):
        base_model = GraphModule(base_spec, block_defs=base_blocks, attach_hooks=False)
        mtp_model = GraphModule(mtp_spec, block_defs=mtp_blocks, attach_hooks=False)

    report = PartialCheckpointLoader.load_matching(mtp_model, base_model.state_dict())
    assert len(report["matched"]) == 1008
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []
    assert len(report["missing"]) > 0


@pytest.mark.parametrize("train_path", _MTP_7B_TRAINS)
def test_7b_mtp_training_configs_validate_hyperparameters(train_path: Path) -> None:
    """Req 5: Both 7B MTP training YAMLs validate with coeff=0.3, warmup=1000, ldw disabled."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    raw = runner.load_recipe(str(train_path))
    runner.validate_recipe(raw)
    cfg = TrainConfig(**raw["training"])
    assert cfg.mtp_loss_coeff == pytest.approx(0.3)
    assert cfg.mtp is not None and cfg.mtp.loss_coeff == pytest.approx(0.3)
    assert cfg.new_param_warmup_steps == 1000
    assert cfg.loop_depth_loss_weight.enabled is False


def test_fp8_compile_and_muon_selection_on_mtp_modules() -> None:
    """Req 5: FP8/Muon select MTP 2D linears (proj/qkv/out/ffn) and skip embeds/norms."""
    model = _tiny_model(with_mtp=True, share_weights=True)
    muon = Muon8BitBuilder()
    skip = ["embed", "lm_head"]

    fp8_names = [
        n for n, m in model.named_modules()
        if n.startswith("mtp.") and TorchTitanFp8Preparer.should_convert_module(n, m, skip)
    ]
    assert any(n.endswith(".proj") for n in fp8_names)
    assert any("qkv_projection" in n or "query_projection" in n for n in fp8_names)
    assert any("output_projection" in n for n in fp8_names)
    assert any("gate_up" in n or "down" in n for n in fp8_names)
    assert not any("offset_embed" in n or "loop_embed" in n or "norm" in n for n in fp8_names)

    leaves = [fqn for fqn, _ in CompileTargets.find_leaves(model) if fqn.startswith("mtp.")]
    assert leaves

    for name, param in model.named_parameters():
        if not name.startswith("mtp."):
            continue
        is_muon = muon._is_muon_param(name, param)
        if any(k in name for k in ("offset_embed", "loop_embed", "norm")):
            assert not is_muon, name
        elif param.ndim >= 2 and any(
            k in name for k in ("proj", "qkv_projection", "output_projection", "gate_up", "down")
        ):
            assert is_muon, name


def test_return_hidden_skips_lm_head_while_returning_mtp_hidden_states() -> None:
    """Req 5: GraphModule.forward(return_hidden=True) skips lm_head and keeps mtp_hidden_states."""
    model = _tiny_model(with_mtp=True, share_weights=False)
    out = model(torch.randint(0, 32, (2, 6)), return_hidden=True)
    assert "logits" not in out
    assert "hidden_states" in out and out["hidden_states"].shape == (2, 6, 16)
    assert "mtp_hidden_states" in out and sorted(out["mtp_hidden_states"].keys()) == [2, 3]


def test_two_phase_warmup_freezes_trunk_then_unfreezes() -> None:
    """Req 5: Steps 1-2 freeze trunk (0.0 delta) while MTP updates; step 3 updates both."""
    base = _tiny_model(with_mtp=False)
    model = _tiny_model(with_mtp=True, share_weights=False)
    report = PartialCheckpointLoader.load_matching(model, base.state_dict())
    unmatched = PartialCheckpointLoader.unmatched_parameter_names(model, report)
    assert len(report["matched"]) == len(base.state_dict()) and unmatched

    sched = NewParamWarmupScheduler(model, unmatched, warmup_steps=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    cfg = TrainConfig(
        precision="fp32", max_steps=4, batch_size=2, seq_len=8,
        mtp_loss_coeff=0.3, strict_grad_flow=False,  # type: ignore[call-arg]
    )
    runner = StepRunner(
        cfg, model, opt, WarmupCosine(base_lr=1e-2, total_steps=4),
        torch.device("cpu"), {}, sum(p.numel() for p in model.parameters()),
    )
    batch = next(iter(_DummyLoader(num_batches=1)))
    trunk_before = model.embed.embedding.weight.detach().clone()  # type: ignore[union-attr]
    mtp_param = next(p for n, p in model.named_parameters() if n in unmatched)
    mtp_before = mtp_param.detach().clone()

    for step in (1, 2):
        sched.apply(step)
        runner.run_step(step, lambda: batch)
    assert torch.equal(model.embed.embedding.weight.detach(), trunk_before)  # type: ignore[union-attr]
    assert not torch.equal(mtp_param.detach(), mtp_before)

    sched.apply(3)
    runner.run_step(3, lambda: batch)
    assert not torch.equal(model.embed.embedding.weight.detach(), trunk_before)  # type: ignore[union-attr]


def test_trainer_init_from_and_resume_roundtrip(tmp_path: Path) -> None:
    """Req 5: Trainer runs 4 steps with init_from + warmup=2 + ckpt and supports resume."""
    base_ckpt = tmp_path / "base.pt"
    torch.save(_tiny_model(with_mtp=False).state_dict(), base_ckpt)
    out_dir = tmp_path / "run"
    cfg = TrainConfig(
        precision="fp32", max_steps=4, batch_size=2, seq_len=8, output_dir=str(out_dir),
        init_from=str(base_ckpt), new_param_warmup_steps=2, save_every_steps=2,
        use_gradient_checkpointing=True, strict_grad_flow=False,
        hf_sync=HfSyncConfig(enabled=False),
        mtp_loss_coeff=0.3,
    )
    trainer = Trainer(cfg, _tiny_model(with_mtp=True), _DummyLoader(), device="cpu")  # type: ignore[arg-type]
    summary = trainer.train()
    assert len(summary["loss_history"]) == 4
    assert all(math.isfinite(v) for v in summary["loss_history"])

    resume_cfg = TrainConfig(
        precision="fp32", max_steps=5, batch_size=2, seq_len=8, output_dir=str(out_dir),
        resume_from=str(out_dir / "latest.pt"), new_param_warmup_steps=2,
        use_gradient_checkpointing=True, strict_grad_flow=False,
        hf_sync=HfSyncConfig(enabled=False),
        mtp_loss_coeff=0.3,
    )
    resumed = Trainer(resume_cfg, _tiny_model(with_mtp=True), _DummyLoader(), device="cpu")  # type: ignore[arg-type]
    resumed_summary = resumed.train()
    assert len(resumed_summary["loss_history"]) >= 1
    assert all(math.isfinite(v) for v in resumed_summary["loss_history"])


def test_validator_emits_mtp_metrics_only_for_mtp_models() -> None:
    """Req 5: Validator emits val/mtp/* keys for MTP model and omits them for non-MTP model."""
    validator = Validator(max_batches=2)
    loader = _DummyLoader(num_batches=2)

    mtp_out = validator.evaluate(_tiny_model(with_mtp=True), loader, torch.device("cpu"), "fp32")
    for key in (
        "val/mtp/loss_ce",
        "val/mtp/perplexity",
        "val/mtp/loss_ratio",
        "val/mtp/offset_loss/2",
        "val/mtp/offset_perplexity/2",
    ):
        assert key in mtp_out and math.isfinite(mtp_out[key]), key

    base_out = validator.evaluate(_tiny_model(with_mtp=False), loader, torch.device("cpu"), "fp32")
    assert not any(k.startswith("val/mtp/") for k in base_out)


def test_metrics_yaml_and_train_config_mtp_loss_coeff_validation() -> None:
    """Req 5: pretrain.yaml registers mtp_quality + mtp_offset_loss; TrainConfig validates coeff."""
    metrics_text = (_REPO / "configs/metrics/pretrain.yaml").read_text(encoding="utf-8")
    metrics_cfg = yaml.safe_load(metrics_text)
    by_type = {m["type"]: m for m in metrics_cfg["metrics"]}
    assert "mtp_offset_loss" in by_type
    assert "mtp_quality" in by_type
    assert by_type["mtp_quality"]["log_console"] is True
    assert by_type["mtp_quality"]["log_tensorboard"] is True
    assert by_type["mtp_quality"]["every_n_steps"] == 25

    default_cfg = TrainConfig()
    assert default_cfg.mtp_loss_coeff == pytest.approx(0.3)  # type: ignore[attr-defined]
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValidationError):
            TrainConfig(mtp_loss_coeff=bad)  # type: ignore[call-arg]
