"""Tests for 2 Looped Blocks model/training configs, e2e execution, FP8, and scheduling."""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.inference.elr_kv_cache import ElrKvCache
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig
from helion.training.engine.progressive_layer_scheduler import ProgressiveLayerScheduler
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer
from helion.training.engine.train_config import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "configs"
MODEL_YAMLS = sorted((CONFIGS_DIR / "models" / "two_looped_blocks").glob("*/*.yaml"))
TRAIN_YAMLS = sorted(
    (CONFIGS_DIR / "training" / "pretrain" / "two_looped_blocks").glob("helion_*/*.yaml")
)

_EXPECTED_DEPTHS: dict[tuple[str, str], tuple[int, int]] = {
    ("helion_700m", "dense"): (17, 25),
    ("helion_700m", "moe_e17"): (17, 25),
    ("helion_1b", "dense"): (21, 31),
    ("helion_1b", "moe_e17"): (21, 31),
    ("helion_2b", "dense"): (41, 61),
    ("helion_2b", "moe_e17"): (21, 31),
    ("helion_5b", "dense"): (41, 61),
    ("helion_5b", "moe_e17"): (41, 61),
    ("helion_7b", "dense"): (57, 85),
    ("helion_7b", "moe_e17"): (57, 85),
    ("helion_8b", "dense"): (61, 91),
    ("helion_8b", "moe_e17"): (81, 121),
}

_FLT_V: dict[str, Any] = {"shape": ["B", "T", "V"], "dtype": "floating"}
_IDS_2D: dict[str, Any] = {"shape": ["B", "T"], "dtype": "int64"}


def _tiny_two_looped_spec(*, is_moe: bool) -> dict[str, Any]:
    """Return a tiny CPU 2-looped-blocks sequential spec (dense or MoE)."""
    dense_ops: dict[str, Any] = {
        "norm": {"type": "rms_norm", "eps": 1.0e-6},
        "self_attn": {
            "type": "grouped_query_attention",
            "num_heads": 2,
            "num_kv_heads": 2,
            "is_causal": True,
            "qk_norm": {"type": "rms_norm", "eps": 1.0e-6},
            "bias": False,
            "dropout": 0.0,
        },
        "ffn": {"type": "swiglu_ffn", "hidden_dim": 32, "bias": False, "dropout": 0.0},
    }
    dense_layer = {
        "type": "transformer_layer",
        "operation_order": ["norm", "self_attn", "norm", "ffn"],
        "ops": dense_ops,
    }
    blocks: dict[str, Any] = {"dense_layer": dense_layer}
    core_type = "dense_layer"
    outputs: dict[str, Any] = {"logits": {"from": "lm_head.logits", **_FLT_V}}

    if is_moe:
        moe_ffn = {
            "type": "moe_ffn",
            "expert_hidden_dim": 16,
            "num_routed_experts": 4,
            "num_shared_experts": 1,
            "top_k": 2,
            "bias": False,
        }
        blocks["moe_layer"] = {"base": "dense_layer", "overrides": {"ops.ffn": moe_ffn}}
        core_type = "moe_layer"
        outputs["core_first_aux_loss"] = {
            "from": "core_first.aux_loss",
            "shape": [],
            "dtype": "floating",
        }
        outputs["core_second_aux_loss"] = {
            "from": "core_second.aux_loss",
            "shape": [],
            "dtype": "floating",
        }

    seq = [
        {"name": "embed", "type": "token_embedding_block"},
        {"name": "prelude", "type": "dense_layer", "stack": 1},
        {
            "name": "core_first",
            "type": core_type,
            "loop": 2,
            "loop_mode": "elr",
            "max_loops": 4,
            "d_cond": 8,
            "low_rank": 4,
        },
        {"name": "bridge_gqa", "type": "dense_layer"},
        {
            "name": "core_second",
            "type": core_type,
            "loop": 2,
            "loop_mode": "elr",
            "max_loops": 4,
            "d_cond": 8,
            "low_rank": 4,
        },
        {"name": "coda", "type": "dense_layer", "stack": 1},
        {"name": "final_norm", "type": "output_norm", "eps": 1.0e-6},
        {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": True},
    ]
    return {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 5,
            "effective_depth": 7,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": blocks,
        "models": {
            "tiny_two_looped": {
                "inputs": {"token_ids": _IDS_2D},
                "sequence": seq,
                "outputs": outputs,
            }
        },
    }


def _build_tiny_two_looped(*, is_moe: bool) -> GraphModule:
    """Expand and instantiate a tiny CPU 2-looped-blocks GraphModule."""
    name, expanded, merged = SequentialModelExpander().expand(_tiny_two_looped_spec(is_moe=is_moe))
    return GraphModule(expanded, level="model", node_path=name, block_defs=merged)


def test_two_looped_blocks_yaml_counts() -> None:
    """Verify expected counts of 2-looped-blocks model (48) and pretrain (49) YAMLs."""
    assert len(MODEL_YAMLS) == 48
    assert len(TRAIN_YAMLS) == 49


@pytest.mark.parametrize(
    "yaml_path",
    MODEL_YAMLS,
    ids=[str(p.relative_to(CONFIGS_DIR / "models" / "two_looped_blocks")) for p in MODEL_YAMLS],
)
def test_two_looped_blocks_model_yaml_validates(yaml_path: Path) -> None:
    """All 48 model YAMLs expand, validate, match depth specs, and wire 2 ELR cores + bridge."""
    runner = RecipeRunner(CONFIGS_DIR)
    raw = runner.load_yaml(yaml_path)
    tier = yaml_path.parent.name
    arch = "moe_e17" if "moe_e17" in yaml_path.stem else "dense"
    exp_layers, exp_depth = _EXPECTED_DEPTHS[(tier, arch)]

    assert int(raw["defaults"]["num_layers"]) == exp_layers
    assert int(raw["defaults"]["effective_depth"]) == exp_depth

    m_name, expanded, merged = SequentialModelExpander().expand(raw, runner.load_block_defs())
    validator = GraphValidator(merged)
    for blk_name, blk_spec in merged.items():
        validator.validate(blk_spec, level="block", node_path=blk_name)
    exec_order = validator.validate(expanded, level="model", node_path=m_name)

    nodes = expanded["nodes"]
    elr_nodes = [n for n, cfg in nodes.items() if cfg.get("loop_mode") == "elr"]
    assert elr_nodes == ["core_first", "core_second"]
    assert "bridge_gqa" in nodes
    assert "loop" not in nodes["bridge_gqa"] and "loop_mode" not in nodes["bridge_gqa"]
    assert (
        exec_order.index("core_first")
        < exec_order.index("bridge_gqa")
        < exec_order.index("core_second")
    )

    if arch == "moe_e17":
        non_logits = [k for k in expanded["outputs"] if k != "logits"]
        assert non_logits, f"Expected MoE aux outputs in {yaml_path}"
        assert all(k.startswith(("core_first_", "core_second_")) for k in non_logits)
        assert any(k.startswith("core_first_") for k in non_logits)
        assert any(k.startswith("core_second_") for k in non_logits)
        sources = [expanded["outputs"][k]["from"] for k in non_logits]
        assert len(sources) == len(set(sources))


@pytest.mark.parametrize(
    "yaml_path",
    TRAIN_YAMLS,
    ids=[
        str(p.relative_to(CONFIGS_DIR / "training" / "pretrain" / "two_looped_blocks"))
        for p in TRAIN_YAMLS
    ],
)
def test_two_looped_blocks_pretrain_yaml_validates(yaml_path: Path) -> None:
    """All 49 pretrain recipes validate via RecipeRunner + TrainConfig and point to 2-looped."""
    runner = RecipeRunner(CONFIGS_DIR)
    raw = runner.load_recipe(yaml_path)
    runner.validate_recipe(raw)
    TrainConfig(**raw["training"])
    model_ref = str(raw["stages"]["pretrain"]["model"])
    assert model_ref.startswith("two_looped_blocks/")
    assert (CONFIGS_DIR / "models" / f"{model_ref}.yaml").is_file()


@pytest.mark.parametrize("is_moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_tiny_two_looped_forward_backward(is_moe: bool, num_loops: int) -> None:
    """Tiny 2-looped dense and MoE models produce finite logits and grads on all stages."""
    torch.manual_seed(42 + num_loops)
    model = _build_tiny_two_looped(is_moe=is_moe)
    model.train()
    tokens = torch.randint(0, 32, (2, 6), dtype=torch.int64)

    out = model(token_ids=tokens, num_loops=num_loops)
    logits = out["logits"]
    assert logits.shape == (2, 6, 32)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    if is_moe:
        loss = loss + 0.1 * (out["core_first_aux_loss"] + out["core_second_aux_loss"])
    loss.backward()

    for stage_name in ("prelude", "core_first", "bridge_gqa", "core_second", "coda"):
        stage = getattr(model, stage_name)
        stage_grads = [p.grad for p in stage.parameters() if p.grad is not None]
        assert stage_grads, f"Missing gradients in {stage_name}"
        assert all(torch.isfinite(g).all() for g in stage_grads)


@pytest.mark.parametrize("is_moe", [False, True], ids=["dense", "moe"])
@pytest.mark.parametrize("cache_mode", ["last_loop", "per_loop"])
def test_tiny_two_looped_elr_kv_cache(is_moe: bool, cache_mode: str) -> None:
    """ElrKvCache prefill + decode runs cleanly in both last_loop and per_loop modes."""
    torch.manual_seed(101)
    model = _build_tiny_two_looped(is_moe=is_moe)
    model.eval()
    prompt = torch.randint(0, 32, (1, 4), dtype=torch.int64)
    next_tok = torch.randint(0, 32, (1, 1), dtype=torch.int64)

    cache = ElrKvCache(mode=cache_mode)  # type: ignore[arg-type]
    with torch.no_grad():
        with cache.step(prompt.shape[1]):
            prefill_logits = model(token_ids=prompt, num_loops=2)["logits"]
        with cache.step(next_tok.shape[1]):
            decode_logits = model(token_ids=next_tok, num_loops=2)["logits"]

    assert prefill_logits.shape == (1, 4, 32) and torch.isfinite(prefill_logits).all()
    assert decode_logits.shape == (1, 1, 32) and torch.isfinite(decode_logits).all()
    assert cache.seq_len == 5
    assert cache.num_slots() > 0


@pytest.mark.parametrize("is_moe", [False, True], ids=["dense", "moe"])
def test_tiny_two_looped_gradient_checkpointing_matches_eager(is_moe: bool) -> None:
    """set_gradient_checkpointing(True, every_n_layers=2) matches uncheckpointed outputs/grads."""
    torch.manual_seed(77)
    model = _build_tiny_two_looped(is_moe=is_moe)
    tokens = torch.randint(0, 32, (2, 5), dtype=torch.int64)

    model.train()
    model.set_gradient_checkpointing(False, every_n_layers=2)
    out_plain = model(token_ids=tokens, num_loops=2)
    loss_plain = out_plain["logits"].pow(2).mean()
    if is_moe:
        loss_plain = loss_plain + 0.1 * (
            out_plain["core_first_aux_loss"] + out_plain["core_second_aux_loss"]
        )
    loss_plain.backward()
    grads_plain = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing(True, every_n_layers=2)
    out_ckpt = model(token_ids=tokens, num_loops=2)
    loss_ckpt = out_ckpt["logits"].pow(2).mean()
    if is_moe:
        loss_ckpt = loss_ckpt + 0.1 * (
            out_ckpt["core_first_aux_loss"] + out_ckpt["core_second_aux_loss"]
        )
    loss_ckpt.backward()
    grads_ckpt = {
        n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
    }

    torch.testing.assert_close(out_ckpt["logits"], out_plain["logits"], atol=1e-5, rtol=1e-5)
    assert set(grads_ckpt) == set(grads_plain)
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], atol=1e-5, rtol=1e-5)


class _DummyBlock(nn.Module):
    """Minimal trainable block for FP8 preparer and progressive scheduler unit tests."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"tokens": self.proj(tokens)}


class _LegacySingleCoreModel(nn.Module):
    """Legacy single-core model with prelude/core/coda attributes and no exec_order."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.prelude = nn.ModuleList([_DummyBlock(8)])
        self.core = ElrLoopRunner(_DummyBlock(8), model_dim=8, num_loops=2, max_loops=4, d_cond=4)
        self.coda = nn.ModuleList([_DummyBlock(8)])
        self.lm_head = nn.Linear(8, 16)


def test_torch_titan_fp8_find_block_containers_multi_core_and_legacy() -> None:
    """_find_block_containers discovers both multi-core exec_order and legacy single-core blocks."""
    multi_model = _build_tiny_two_looped(is_moe=False)
    found = TorchTitanFp8Preparer._find_block_containers(multi_model)
    assert [(name, is_core) for name, _, is_core in found] == [
        ("prelude", False),
        ("core_first.block", True),
        ("bridge_gqa", False),
        ("core_second.block", True),
        ("coda", False),
    ]
    assert found[1][1] is multi_model.core_first.block
    assert found[3][1] is multi_model.core_second.block

    legacy = _LegacySingleCoreModel()
    legacy_found = TorchTitanFp8Preparer._find_block_containers(legacy)
    assert [(name, is_core) for name, _, is_core in legacy_found] == [
        ("prelude.0", False),
        ("core.block", True),
        ("coda.0", False),
    ]
    assert legacy_found[1][1] is legacy.core.block


def test_progressive_layer_scheduler_multi_core_and_single_core() -> None:
    """ProgressiveLayerScheduler supports multi-core macro/layer stages and single-core fallback."""
    multi_model = _build_tiny_two_looped(is_moe=False)

    macro_cfg = ProgressiveLayerConfig(
        enabled=True, granularity="auto", steps_per_stage=2, upper_sample_fraction=0.0,
        min_upper_sampled=0, seed=0,
    )
    macro_sched = ProgressiveLayerScheduler(multi_model, macro_cfg)
    assert macro_sched.granularity == "macro"
    assert [name for name, _ in macro_sched.stages] == [
        "prelude", "core_first", "bridge_gqa", "core_second", "coda",
    ]
    status_1 = macro_sched.apply(1)
    assert status_1["active_stage"] == "prelude" and status_1["frozen_stages"] == []
    status_5 = macro_sched.apply(5)
    assert status_5["active_stage"] == "bridge_gqa"
    assert status_5["frozen_stages"] == ["prelude", "core_first"]

    layer_cfg = ProgressiveLayerConfig(
        enabled=True, granularity="layer", steps_per_stage=1, upper_sample_fraction=0.0,
        min_upper_sampled=0, seed=0,
    )
    layer_sched = ProgressiveLayerScheduler(multi_model, layer_cfg)
    layer_names = [name for name, _ in layer_sched.stages]
    assert any(n.startswith("core_first.block") for n in layer_names)
    assert any(n.startswith("core_second.block") for n in layer_names)
    assert any(n.startswith("bridge_gqa") for n in layer_names)

    legacy = _LegacySingleCoreModel()
    legacy_macro = ProgressiveLayerScheduler(legacy, macro_cfg)
    assert legacy_macro.granularity == "macro"
    assert [name for name, _ in legacy_macro.stages] == ["prelude", "core", "coda"]
    legacy_layer = ProgressiveLayerScheduler(legacy, layer_cfg)
    assert [name for name, _ in legacy_layer.stages] == ["prelude.0", "core.block", "coda.0"]
