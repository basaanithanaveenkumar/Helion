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
from helion.nn.blocks.heads.deepseek_mtp_head import DeepSeekMtpHead
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.engine.compile_targets import CompileTargets
from helion.training.engine.deepseek_mtp_attacher import DeepSeekMtpAttacher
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
_MTP_7B_TRAIN_VARIANTS = (
    (
        _REPO
        / "configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_chained.yaml",
        "chained",
        8192,
        1,
        5,
        [1, 1, 1, 1, 1],
        False,
    ),
    (
        _REPO
        / "configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_looped.yaml",
        "looped",
        8192,
        2,
        4,
        [2, 3, 4, 5],
        False,
    ),
    (
        _REPO
        / "configs/training/pretrain/helion_7b_mtp/"
        "dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped.yaml",
        "elr_looped",
        8192,
        2,
        4,
        [2, 3, 4, 5],
        True,
    ),
    (
        _REPO
        / "configs/training/pretrain/helion_7b_mtp/"
        "dense_looped_k1_8_fp8_rtx6000_mtp_elr_chained.yaml",
        "elr_chained",
        8192,
        1,
        5,
        [1, 1, 1, 1, 1],
        True,
    ),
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
    """7B MTP model YAMLs validate and load 1,008/1,008 base checkpoint keys on meta."""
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


@pytest.mark.parametrize(
    (
        "train_path",
        "expected_variant",
        "expected_ffn",
        "expected_layers",
        "expected_offsets",
        "expected_loops",
        "expected_elr",
    ),
    _MTP_7B_TRAIN_VARIANTS,
)
def test_7b_mtp_all_four_training_configs_validate_and_match_1008_base_keys(
    train_path: Path,
    expected_variant: str,
    expected_ffn: int,
    expected_layers: int,
    expected_offsets: int,
    expected_loops: list[int],
    expected_elr: bool,
) -> None:
    """All 4 7B MTP training YAMLs validate and load 1,008/1,008 base trunk keys on meta."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    runner = RecipeRunner()
    raw = runner.load_recipe(str(train_path))
    runner.validate_recipe(raw)
    cfg = TrainConfig(**raw["training"])
    assert cfg.mtp_loss_coeff == pytest.approx(0.3)
    assert cfg.mtp is not None
    assert cfg.mtp.variant == expected_variant
    assert cfg.mtp.loss_coeff == pytest.approx(0.3)
    assert cfg.mtp.resolved_ffn_hidden_dim() == expected_ffn
    assert cfg.mtp.resolved_num_layers_per_stage() == expected_layers
    assert cfg.mtp.resolved_num_offsets() == expected_offsets
    assert cfg.mtp.resolved_loop_counts() == expected_loops
    assert cfg.mtp.uses_elr() is expected_elr
    assert cfg.new_param_warmup_steps == 1000
    assert cfg.loop_depth_loss_weight.enabled is False

    base_spec, base_blocks = _expand_yaml(_BASE_7B)
    with torch.device("meta"):
        base_model = GraphModule(base_spec, block_defs=base_blocks, attach_hooks=False)
        mtp_model = GraphModule(base_spec, block_defs=base_blocks, attach_hooks=False)
        DeepSeekMtpAttacher.attach(mtp_model, cfg.mtp)

    head = mtp_model.deepseek_mtp
    assert isinstance(head, DeepSeekMtpHead)
    assert head.use_elr is expected_elr
    assert head.num_layers_per_stage == expected_layers
    assert head.num_offsets == expected_offsets
    assert head.loop_counts == expected_loops

    report = PartialCheckpointLoader.load_matching(mtp_model, base_model.state_dict())
    assert len(report["matched"]) == 1008
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []
    assert len(report["missing"]) > 0


def test_fp8_compile_and_muon_selection_on_mtp_modules() -> None:
    """FP8/Muon select MTP 2D linears (proj/qkv/out/ffn) and skip embeds/norms."""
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
    """GraphModule.forward(return_hidden=True) skips lm_head and keeps mtp_hidden_states."""
    model = _tiny_model(with_mtp=True, share_weights=False)
    out = model(torch.randint(0, 32, (2, 6)), return_hidden=True)
    assert "logits" not in out
    assert "hidden_states" in out and out["hidden_states"].shape == (2, 6, 16)
    assert "mtp_hidden_states" in out and sorted(out["mtp_hidden_states"].keys()) == [2, 3]


def test_two_phase_warmup_freezes_trunk_then_unfreezes() -> None:
    """Steps 1-2 freeze trunk (0.0 delta) while MTP updates; step 3 updates both."""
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
    """Trainer runs 4 steps with init_from + warmup=2 + ckpt and supports resume."""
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
    """Validator emits val/mtp/* keys for MTP model and omits them for non-MTP model."""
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
    """pretrain.yaml registers mtp_quality + mtp_offset_loss; TrainConfig validates coeff."""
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


def test_7b_elr_looped_moe_meta_device_audit() -> None:
    """Spec 1.4 & 2.8: 7B elr_looped_moe meta audit matches exact param/key/FP8/Muon/compile."""
    from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config

    model_path = _REPO / "configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_elr_looped_moe.yaml"
    base_spec, base_blocks = _expand_yaml(_BASE_7B)
    mtp_spec, mtp_blocks = _expand_yaml(model_path)
    with torch.device("meta"):
        base_model = GraphModule(base_spec, block_defs=base_blocks, attach_hooks=False)
        mtp_model = GraphModule(mtp_spec, block_defs=mtp_blocks, attach_hooks=False)

    total_params = sum(p.numel() for p in mtp_model.parameters())
    base_params = sum(p.numel() for p in base_model.parameters())
    assert total_params == 7_054_939_136
    assert total_params - base_params == 269_891_072

    report = PartialCheckpointLoader.load_matching(mtp_model, base_model.state_dict())
    assert len(report["matched"]) == 1008
    assert len(report["missing"]) == 117
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []

    missing_set = set(report["missing"])
    skip_patterns = TorchTitanFp8Config().skip_module_patterns
    fp8_count = 0
    bf16_count = 0
    for name, mod in mtp_model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if f"{name}.weight" not in missing_set:
            continue
        if TorchTitanFp8Preparer.should_convert_module(name, mod, skip_patterns):
            fp8_count += 1
        else:
            bf16_count += 1
    assert fp8_count == 59
    assert bf16_count == 36

    muon = Muon8BitBuilder()
    muon_new = 0
    adamw_new = 0
    for name, param in mtp_model.named_parameters():
        if name not in missing_set:
            continue
        if muon._is_muon_param(name, param):
            muon_new += param.numel()
        else:
            adamw_new += param.numel()
    assert muon_new == 240_648_192
    assert adamw_new == 29_242_880

    mtp_leaves = [
        fqn
        for fqn, _ in CompileTargets.find_leaves(mtp_model)
        if any(k.startswith(f"{fqn}.") for k in missing_set)
    ]
    assert len(mtp_leaves) == 34


def test_7b_stage2_elr_looped_moe_training_yaml() -> None:
    """Spec 2.8: Stage 2 training YAML validates and matches all exact hyperparameters."""
    from helion.core.nodes.recipe_runner import RecipeRunner

    train_path = (
        _REPO
        / "configs/training/pretrain/helion_7b_mtp/"
        "dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml"
    )
    runner = RecipeRunner()
    raw = runner.load_recipe(str(train_path))
    runner.validate_recipe(raw)
    cfg = TrainConfig(**raw["training"])

    assert cfg.mixed_depth_loop_choices == [2, 4, 6, 8]
    assert cfg.ensure_these_k_everystep == [1]
    assert cfg.mixed_depth_warmup_steps == 0
    assert cfg.mixed_depth_warmup_fraction == pytest.approx(0.0)
    assert cfg.loop_depth_loss_weight.enabled is True
    assert cfg.loop_depth_loss_weight.scale_mtp_loss is True
    assert cfg.new_param_warmup_steps == 0
    assert cfg.init_from_hf_path is None
    assert cfg.auto_resume is True
    assert cfg.auto_resume_from_hf is True
    assert cfg.init_restore_loader is True
    assert cfg.output_dir.endswith("helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe")
    assert cfg.mtp is not None
    assert cfg.mtp.variant == "elr_looped_moe"
    assert cfg.mtp.num_routed_experts == 8
    assert cfg.mtp.num_shared_experts == 1
    assert cfg.mtp.top_k == 2
    assert cfg.mtp.expert_hidden_dim == 1024
    assert cfg.mtp.offset_dim == 512
    assert cfg.mtp.loss_coeff == pytest.approx(0.5)
    assert cfg.mtp_loss_coeff == pytest.approx(0.5)
    assert cfg.schedule is not None
    assert cfg.schedule["warmup_steps"] == 800
    assert cfg.save_every_steps == 500
    assert cfg.batch_size == 2
    assert cfg.grad_accum_steps == 4
    assert cfg.checkpoint_every_n_layers == 7


def _tiny_attachable_trunk() -> GraphModule:
    """Build a tiny CPU GraphModule with embed, core attn, final_norm, and lm_head."""
    spec: dict[str, Any] = {
        "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
        "direct_layers": ["core"],
        "nodes": {
            "embed": {
                "type": "token_embedding_block",
                "vocab_size": 32,
                "model_dim": 16,
                "inputs": {"token_ids": "token_ids"},
            },
            "core": {
                "type": "grouped_query_attention",
                "model_dim": 16,
                "num_heads": 2,
                "num_kv_heads": 1,
                "is_causal": True,
                "use_qk_norm": True,
                "use_rope": True,
                "max_seq_len": 16,
                "inputs": {"tokens": "embed.tokens"},
            },
            "final_norm": {
                "type": "output_norm",
                "model_dim": 16,
                "eps": 1e-6,
                "inputs": {"tokens": "core.output"},
            },
            "lm_head": {
                "type": "causal_lm_head",
                "model_dim": 16,
                "vocab_size": 32,
                "tie_embeddings": False,
                "inputs": {"hidden_states": "final_norm.tokens"},
            },
        },
        "outputs": {
            "logits": {"from": "lm_head.logits", "shape": ["B", "T", 32], "dtype": "floating"}
        },
    }
    return GraphModule(spec, level="model", attach_hooks=False)


def test_step_runner_elr_looped_moe_aux_loss_and_router_bias() -> None:
    """Spec 2.5: mtp_aux_loss enters total loss when moe_aux_coeff > 0 and router bias updates."""
    from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig

    def _build_tiny_moe() -> GraphModule:
        torch.manual_seed(71)
        model = _tiny_attachable_trunk()
        DeepSeekMtpAttacher.attach(
            model,
            DeepSeekMtpConfig(
                variant="elr_looped_moe",
                num_offsets=2,
                ffn_hidden_dim=32,
                d_cond=16,
                low_rank=8,
                offset_dim=16,
                offset_emb_dim=16,
                num_routed_experts=4,
                num_shared_experts=1,
                top_k=2,
                expert_hidden_dim=16,
            ),
        )
        return model

    batch = next(iter(_DummyLoader(num_batches=1)))
    model_no_aux = _build_tiny_moe()
    model_with_aux = _build_tiny_moe()
    model_with_aux.load_state_dict(model_no_aux.state_dict())

    cfg_no_aux = TrainConfig(
        precision="fp32", max_steps=2, batch_size=2, seq_len=8,
        mtp_loss_coeff=0.3, moe_aux_coeff=0.0, router_bias_rate=0.0,
        strict_grad_flow=False,
    )
    cfg_with_aux = TrainConfig(
        precision="fp32", max_steps=2, batch_size=2, seq_len=8,
        mtp_loss_coeff=0.3, moe_aux_coeff=0.1, router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    runner_no = StepRunner(
        cfg_no_aux, model_no_aux, torch.optim.AdamW(model_no_aux.parameters(), lr=1e-3),
        WarmupCosine(base_lr=1e-3, total_steps=2), torch.device("cpu"), {},
        sum(p.numel() for p in model_no_aux.parameters()),
    )
    runner_yes = StepRunner(
        cfg_with_aux, model_with_aux, torch.optim.AdamW(model_with_aux.parameters(), lr=1e-3),
        WarmupCosine(base_lr=1e-3, total_steps=2), torch.device("cpu"), {},
        sum(p.numel() for p in model_with_aux.parameters()),
    )

    stage = model_with_aux.deepseek_mtp.shared_stage  # type: ignore[union-attr]
    bias_before = stage.layers[0].ffn.router.expert_bias.detach().clone()

    loss_no, _, _, _ = runner_no.run_step(1, lambda: batch)
    loss_yes, _, _, _ = runner_yes.run_step(1, lambda: batch)
    assert loss_yes > loss_no
    assert model_with_aux.deepseek_mtp.last_aux_loss is None  # type: ignore[union-attr]
    bias_after = stage.layers[0].ffn.router.expert_bias.detach()
    assert not torch.equal(bias_before, bias_after)


def test_new_param_warmup_500_freezes_trunk_trains_elr_looped_moe() -> None:
    """Spec 2.7: new_param_warmup_steps=500 freezes matched trunk at step 1 while MTP MoE trains."""
    from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig

    torch.manual_seed(73)
    base = _tiny_attachable_trunk()
    model = _tiny_attachable_trunk()
    DeepSeekMtpAttacher.attach(
        model,
        DeepSeekMtpConfig(
            variant="elr_looped_moe",
            num_offsets=2,
            ffn_hidden_dim=32,
            d_cond=16,
            low_rank=8,
            offset_dim=16,
            offset_emb_dim=16,
            num_routed_experts=4,
            num_shared_experts=1,
            top_k=2,
            expert_hidden_dim=16,
        ),
    )
    report = PartialCheckpointLoader.load_matching(model, base.state_dict())
    unmatched = PartialCheckpointLoader.unmatched_parameter_names(model, report)
    assert unmatched

    sched = NewParamWarmupScheduler(model, unmatched, warmup_steps=500)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    cfg = TrainConfig(
        precision="fp32", max_steps=5, batch_size=2, seq_len=8,
        mtp_loss_coeff=0.3, moe_aux_coeff=0.01, strict_grad_flow=False,
    )
    runner = StepRunner(
        cfg, model, opt, WarmupCosine(base_lr=1e-2, total_steps=5),
        torch.device("cpu"), {}, sum(p.numel() for p in model.parameters()),
    )
    batch = next(iter(_DummyLoader(num_batches=1)))
    trunk_before = model.embed.embedding.weight.detach().clone()  # type: ignore[union-attr]
    mtp_param = next(p for n, p in model.named_parameters() if n in unmatched)
    mtp_before = mtp_param.detach().clone()

    sched.apply(1)
    runner.run_step(1, lambda: batch)
    assert model.embed.embedding.weight.grad is None  # type: ignore[union-attr]
    assert torch.equal(model.embed.embedding.weight.detach(), trunk_before)  # type: ignore[union-attr]
    assert not torch.equal(mtp_param.detach(), mtp_before)


def test_step_runner_step1_mixed_depth_k2_then_k1_no_index_error() -> None:
    """Spec 2.11: mixed-depth StepRunner.run_step(1) with k=2 then k=1 never raises IndexError."""
    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 1,
            "effective_depth": 2,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "moe_layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "grouped_query_attention",
                        "num_heads": 2,
                        "num_kv_heads": 2,
                        "is_causal": True,
                        "bias": False,
                        "dropout": 0.0,
                    },
                    "ffn": {
                        "type": "deepseek_moe",
                        "expert_hidden_dim": 16,
                        "num_routed_experts": 4,
                        "num_shared_experts": 1,
                        "top_k": 2,
                        "bias": False,
                        "dropout": 0.0,
                    },
                },
            },
        },
        "models": {
            "tiny_looped_moe": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {
                        "name": "core",
                        "type": "moe_layer",
                        "loop": 2,
                        "loop_mode": "elr",
                        "max_loops": 2,
                        "d_cond": 8,
                        "low_rank": 4,
                    },
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": False},
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits",
                        "shape": ["B", "T", "V"],
                        "dtype": "floating",
                    }
                },
            },
        },
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    torch.manual_seed(79)
    model = GraphModule(spec, level="model", block_defs=blocks, attach_hooks=False)

    seen_loops: list[int | None] = []
    orig_forward = model.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_loops.append(kwargs.get("num_loops"))
        return orig_forward(*args, **kwargs)

    model.forward = _spy_forward  # type: ignore[method-assign]

    # Seed 0 produces microbatch plan [2, 1] at step 1 (longer k=2 record before shorter k=1).
    cfg = TrainConfig(
        seed=0,
        precision="fp32",
        max_steps=4,
        batch_size=2,
        seq_len=8,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="warmup_then_sample",
        mixed_depth_warmup_steps=0,
        mixed_depth_loop_choices=[2],
        ensure_these_k_everystep=[1],
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    runner = StepRunner(
        cfg,
        model,
        opt,
        WarmupCosine(base_lr=1e-3, total_steps=4),
        torch.device("cpu"),
        {},
        sum(p.numel() for p in model.parameters()),
    )
    batch = next(iter(_DummyLoader(num_batches=1)))

    loss_1, outputs_1, _, _ = runner.run_step(1, lambda: batch)
    assert seen_loops == [2, 1]
    assert math.isfinite(loss_1)
    assert outputs_1["act_rms"] is not None and len(outputs_1["act_rms"]) == 2
    assert outputs_1["act_max_over_rms"] is not None and len(outputs_1["act_max_over_rms"]) == 2
    assert len(outputs_1["expert_load"]) == 1

    # Step 2 disables fp32 activation diagnostics while keeping expert_load for router updates.
    loss_2, outputs_2, _, _ = runner.run_step(2, lambda: batch)
    assert math.isfinite(loss_2)
    assert model.collect_diagnostics is False
    assert outputs_2["act_rms"] is None
    assert len(outputs_2["expert_load"]) == 1


def test_step_runner_elr_looped_moe_feeds_pretrain_metric_suite() -> None:
    """Round-3: mixed-depth StepRunner + elr_looped_moe feeds pretrain.yaml MetricSuite."""
    from helion.logging_utils.metric_suite import MetricSuite
    from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig

    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 1,
            "effective_depth": 2,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "dense_layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "grouped_query_attention",
                        "num_heads": 2,
                        "num_kv_heads": 2,
                        "is_causal": True,
                        "bias": False,
                        "dropout": 0.0,
                    },
                    "ffn": {
                        "type": "swiglu_ffn",
                        "hidden_dim": 32,
                        "bias": False,
                        "dropout": 0.0,
                    },
                },
            },
        },
        "models": {
            "tiny_elr": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {
                        "name": "core",
                        "type": "dense_layer",
                        "loop": 2,
                        "loop_mode": "elr",
                        "max_loops": 2,
                        "d_cond": 8,
                        "low_rank": 4,
                    },
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": False},
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits",
                        "shape": ["B", "T", "V"],
                        "dtype": "floating",
                    }
                },
            },
        },
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    torch.manual_seed(89)
    model = GraphModule(spec, level="model", block_defs=blocks, attach_hooks=False)
    DeepSeekMtpAttacher.attach(
        model,
        DeepSeekMtpConfig(
            variant="elr_looped_moe",
            num_offsets=2,
            ffn_hidden_dim=32,
            d_cond=8,
            low_rank=4,
            offset_dim=8,
            offset_emb_dim=8,
            num_routed_experts=4,
            num_shared_experts=1,
            top_k=2,
            expert_hidden_dim=16,
        ),
    )

    cfg = TrainConfig(
        seed=0,
        precision="fp32",
        max_steps=4,
        batch_size=2,
        seq_len=8,
        grad_accum_steps=2,
        use_mixed_depth_loops=True,
        mixed_depth_mode="warmup_then_sample",
        mixed_depth_warmup_steps=0,
        mixed_depth_loop_choices=[2],
        ensure_these_k_everystep=[1],
        mtp_loss_coeff=0.3,
        moe_aux_coeff=0.01,
        router_bias_rate=0.05,
        strict_grad_flow=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    runner = StepRunner(
        cfg,
        model,
        opt,
        WarmupCosine(base_lr=1e-3, total_steps=4),
        torch.device("cpu"),
        {},
        sum(p.numel() for p in model.parameters()),
    )
    batch = next(iter(_DummyLoader(num_batches=1)))

    loss, outputs, _, _ = runner.run_step(1, lambda: batch)
    assert math.isfinite(loss)
    assert set(outputs["per_loop_nll"].keys()) == {1, 2}
    assert set(outputs["per_loop_mtp_loss"].keys()) == {1, 2}
    assert outputs["moe_aux_loss"] is not None and math.isfinite(outputs["moe_aux_loss"])
    assert "loop/act_rms_max" in outputs and math.isfinite(outputs["loop/act_rms_max"])
    assert "loop/state_delta_norm_max" in outputs and math.isfinite(
        outputs["loop/state_delta_norm_max"]
    )

    suite = MetricSuite.from_yaml(_REPO / "configs/metrics/pretrain.yaml")
    suite.update(outputs)
    console, tb = suite.collect(step=500)
    for key in (
        "perplexity/k1",
        "perplexity/k2",
        "loss_ce/k1",
        "loss_ce/k2",
        "loop/k1_minus_kmax_loss",
        "loop/kmax_over_k1_ppl",
        "expert_load/entropy_norm",
        "moe/aux_loss",
        "loop/act_rms_max",
        "loop/state_delta_norm_max",
        "mtp/loss_by_loop/k1",
        "mtp/loss_by_loop/k2",
        "mtp/ppl_by_loop/k1",
        "mtp/ppl_by_loop/k2",
    ):
        assert key in tb and math.isfinite(tb[key]), key
    for key in ("perplexity/k1", "perplexity/k2", "expert_load/entropy_norm", "moe/aux_loss"):
        assert key in console and math.isfinite(console[key]), key


def test_step_runner_mtp_coeff_zero_runs_fused_mtp_loss_under_no_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-3: mtp_loss_coeff=0.0 evaluates fused_mtp_loss under torch.no_grad()."""
    batch = next(iter(_DummyLoader(num_batches=1)))

    def _run_with_coeff(coeff: float) -> tuple[list[bool], dict[str, Any]]:
        torch.manual_seed(91)
        model = _tiny_model(with_mtp=True, share_weights=False)
        cfg = TrainConfig(
            precision="fp32",
            max_steps=2,
            batch_size=2,
            seq_len=8,
            mtp_loss_coeff=coeff,
            strict_grad_flow=False,
        )
        runner = StepRunner(
            cfg,
            model,
            torch.optim.AdamW(model.parameters(), lr=1e-3),
            WarmupCosine(base_lr=1e-3, total_steps=2),
            torch.device("cpu"),
            {},
            sum(p.numel() for p in model.parameters()),
        )
        grad_enabled_flags: list[bool] = []
        orig_fused = runner.fused_mtp_loss

        def _spy_fused(*args: Any, **kwargs: Any) -> Any:
            grad_enabled_flags.append(torch.is_grad_enabled())
            return orig_fused(*args, **kwargs)

        monkeypatch.setattr(runner, "fused_mtp_loss", _spy_fused)
        _, outputs, _, _ = runner.run_step(1, lambda: batch)
        return grad_enabled_flags, outputs

    flags_zero, out_zero = _run_with_coeff(0.0)
    assert flags_zero == [False]
    assert out_zero["mtp_per_offset_loss"] is not None
    assert all(math.isfinite(v) for v in out_zero["mtp_per_offset_loss"].values())

    flags_nonzero, _ = _run_with_coeff(0.3)
    assert flags_nonzero == [True]


def test_resume_with_zero_new_param_warmup_overrides_saved_freeze(tmp_path: Path) -> None:
    """Resuming with new_param_warmup_steps=0 overrides saved freeze and updates all layers."""
    torch.manual_seed(101)
    base_model = _tiny_model(with_mtp=False)
    base_ckpt = tmp_path / "base.pt"
    torch.save(base_model.state_dict(), base_ckpt)
    out_dir = tmp_path / "run"

    # Step 1: train with active frozen-trunk warmup (500 steps) and save latest.pt.
    warmup_cfg = TrainConfig(
        precision="fp32", max_steps=1, batch_size=2, seq_len=8, lr=1e-2,
        output_dir=str(out_dir), init_from=str(base_ckpt), new_param_warmup_steps=500,
        save_every_steps=1, strict_grad_flow=False, hf_sync=HfSyncConfig(enabled=False),
        mtp_loss_coeff=0.5,
    )
    model_step1 = _tiny_model(with_mtp=True)
    Trainer(warmup_cfg, model_step1, _DummyLoader(), device="cpu").train()  # type: ignore[arg-type]

    latest = out_dir / "latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=True)
    assert saved["new_param_warmup"]["active"] is True
    assert saved["new_param_warmup"]["warmup_steps"] == 500
    trunk_key = "embed.embedding.embedding.weight"
    trunk_after_step1 = saved["model"][trunk_key].clone()
    mtp_key = next(k for k in saved["model"] if k.startswith("mtp."))
    mtp_after_step1 = saved["model"][mtp_key].clone()
    assert torch.equal(trunk_after_step1, base_model.state_dict()[trunk_key])

    # Step 2: resume from latest.pt with new_param_warmup_steps=0 -> both trunk & MTP update.
    resume_cfg = TrainConfig(
        precision="fp32", max_steps=2, batch_size=2, seq_len=8, lr=1e-2,
        output_dir=str(out_dir), resume_from=str(latest), new_param_warmup_steps=0,
        save_every_steps=10, strict_grad_flow=False, hf_sync=HfSyncConfig(enabled=False),
        mtp_loss_coeff=0.5,
    )
    model_step2 = _tiny_model(with_mtp=True)
    resumed = Trainer(resume_cfg, model_step2, _DummyLoader(), device="cpu")  # type: ignore[arg-type]
    summary = resumed.train()
    assert len(summary["loss_history"]) == 1 and math.isfinite(summary["loss_history"][0])
    assert resumed.new_param_warmup is None
    assert all(p.requires_grad for p in model_step2.parameters())
    assert not torch.equal(model_step2.state_dict()[trunk_key], trunk_after_step1)
    assert not torch.equal(model_step2.state_dict()[mtp_key], mtp_after_step1)


def test_trainer_infer_saved_batch_size_reads_resolved_and_full_config(tmp_path: Path) -> None:
    """Trainer._infer_saved_batch_size reads resolved_config.yaml, falls back to full_config."""
    ckpt = tmp_path / "latest.pt"
    assert Trainer._infer_saved_batch_size(ckpt) is None

    # Falls back to full_config.yaml (training.batch_size) when resolved_config.yaml is absent.
    full_cfg = tmp_path / "full_config.yaml"
    full_cfg.write_text("training:\n  batch_size: 4\n", encoding="utf-8")
    assert Trainer._infer_saved_batch_size(ckpt) == 4

    # Prefers resolved_config.yaml (top-level batch_size) over full_config.yaml.
    resolved_cfg = tmp_path / "resolved_config.yaml"
    resolved_cfg.write_text("batch_size: 2\n", encoding="utf-8")
    assert Trainer._infer_saved_batch_size(ckpt) == 2

    # Invalid / non-positive / boolean / corrupt entries fall back or return None.
    resolved_cfg.write_text("batch_size: true\n", encoding="utf-8")
    assert Trainer._infer_saved_batch_size(ckpt) == 4
    full_cfg.write_text("training:\n  batch_size: 0\n", encoding="utf-8")
    assert Trainer._infer_saved_batch_size(ckpt) is None
    resolved_cfg.write_text(":::bad_yaml:::[", encoding="utf-8")
    full_cfg.unlink()
    assert Trainer._infer_saved_batch_size(ckpt) is None
