"""Black-box contract tests for SegmentCheckpointer single-level checkpointing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.utils.checkpoint as ckpt_mod
import yaml

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.segment_checkpointer import SegmentCheckpointer
from helion.core.nodes.sequential_model_expander import SequentialModelExpander

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_dense_block_def() -> dict[str, Any]:
    return {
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
    }


def _make_moe_block_def() -> dict[str, Any]:
    return {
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
                "type": "moe_ffn",
                "num_routed_experts": 4,
                "num_shared_experts": 1,
                "top_k": 2,
                "expert_hidden_dim": 16,
                "bias": False,
                "dropout": 0.0,
            },
        },
    }


def _make_stage_block(block_name: str, num_layers: int, *, use_moe: bool) -> dict[str, Any]:
    """Build a stage block (prelude/core/coda) with a stacked layer sequence."""
    flt_3d = {"shape": ["B", "T", "D"], "dtype": "floating"}
    seq_entry: dict[str, Any] = {"name": "layers", "type": block_name, "stack": num_layers}
    outputs: dict[str, Any] = {"tokens": {"from": "layers.tokens", **flt_3d}}
    if use_moe:
        seq_entry["collect"] = ["aux_loss"]
        outputs["aux_loss"] = {
            "from": "layers.aux_loss",
            "shape": [num_layers],
            "dtype": "floating",
        }
    return {
        "inputs": {"tokens": flt_3d},
        "sequence": [seq_entry],
        "outputs": outputs,
    }


def _build_3stage_model(
    *,
    prelude_layers: int = 3,
    core_layers: int = 4,
    coda_layers: int = 3,
    looped: bool = True,
    use_moe: bool = False,
    seed: int = 123,
) -> GraphModule:
    block_name = "moe_layer" if use_moe else "dense_layer"
    block_def = _make_moe_block_def() if use_moe else _make_dense_block_def()

    core_stage: dict[str, Any] = {"name": "core", "type": "core_stage"}
    if looped:
        core_stage.update(
            {
                "loop": 2,
                "loop_mode": "elr",
                "max_loops": 2,
                "d_cond": 8,
                "low_rank": 4,
            }
        )

    outputs: dict[str, Any] = {
        "logits": {"from": "lm_head.logits", "shape": ["B", "T", "V"], "dtype": "floating"}
    }
    if use_moe:
        outputs["prelude_aux_loss"] = {
            "from": "prelude.aux_loss",
            "shape": [prelude_layers],
            "dtype": "floating",
        }
        outputs["core_aux_loss"] = {
            "from": "core.aux_loss",
            "shape": [core_layers],
            "dtype": "floating",
        }
        outputs["coda_aux_loss"] = {
            "from": "coda.aux_loss",
            "shape": [coda_layers],
            "dtype": "floating",
        }

    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": prelude_layers + core_layers + coda_layers,
            "effective_depth": (
                prelude_layers + (core_layers * 2 if looped else core_layers) + coda_layers
            ),
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            block_name: block_def,
            "prelude_stage": _make_stage_block(block_name, prelude_layers, use_moe=use_moe),
            "core_stage": _make_stage_block(block_name, core_layers, use_moe=use_moe),
            "coda_stage": _make_stage_block(block_name, coda_layers, use_moe=use_moe),
        },
        "models": {
            "tiny_3stage": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "prelude", "type": "prelude_stage"},
                    core_stage,
                    {"name": "coda", "type": "coda_stage"},
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": True},
                ],
                "outputs": outputs,
            }
        },
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    torch.manual_seed(seed)
    return GraphModule(spec, level="model", block_defs=blocks)


def _install_checkpoint_spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Wrap torch.utils.checkpoint.checkpoint to record nesting depth and call count."""
    import helion.core.nodes.elr_loop_runner as elr_mod
    import helion.core.nodes.graph_module as gm_mod
    import helion.core.nodes.segment_checkpointer as sc_mod

    stats = {"current_depth": 0, "max_depth": 0, "calls": 0}
    orig_checkpoint = ckpt_mod.checkpoint

    def _wrapped(function: Any, *args: Any, **kwargs: Any) -> Any:
        stats["calls"] += 1
        stats["current_depth"] += 1
        if stats["current_depth"] > stats["max_depth"]:
            stats["max_depth"] = stats["current_depth"]
        try:
            return orig_checkpoint(function, *args, **kwargs)
        finally:
            stats["current_depth"] -= 1

    monkeypatch.setattr(ckpt_mod, "checkpoint", _wrapped)
    for mod in (sc_mod, gm_mod, elr_mod):
        if hasattr(mod, "checkpoint"):
            monkeypatch.setattr(mod, "checkpoint", _wrapped)
    return stats


@pytest.mark.parametrize("num_loops", [1, 2])
@pytest.mark.parametrize("every_n", [2, 4])
def test_single_level_checkpointing_dense_elr_depth_and_call_count(
    monkeypatch: pytest.MonkeyPatch, num_loops: int, every_n: int
) -> None:
    """Dense ELR 3-stage model checkpoints at max_depth==1 with exact ceil(layers/every_n) calls."""
    model = _build_3stage_model(
        prelude_layers=3, core_layers=4, coda_layers=3, looped=True, use_moe=False
    )
    model.set_gradient_checkpointing(True, every_n_layers=every_n)
    model.train()

    stats = _install_checkpoint_spy(monkeypatch)
    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out = model(token_ids=ids, num_loops=num_loops)
    out["logits"].sum().backward()

    wrapper_calls = 2 * num_loops - 1  # (num_loops - 1) entry_modulation + num_loops adaptive_delta
    expected_calls = (
        math.ceil(3 / every_n)
        + num_loops * math.ceil(4 / every_n)
        + wrapper_calls
        + math.ceil(3 / every_n)
    )
    assert stats["max_depth"] == 1
    assert stats["calls"] == expected_calls


@pytest.mark.parametrize("route_replay", [False, True])
def test_single_level_checkpointing_moe_elr_depth_and_call_count(
    monkeypatch: pytest.MonkeyPatch, route_replay: bool
) -> None:
    """MoE ELR 3-stage model checkpoints at max_depth==1 for both route_replay modes."""
    model = _build_3stage_model(
        prelude_layers=2, core_layers=4, coda_layers=2, looped=True, use_moe=True
    )
    model.core.route_replay = route_replay
    model.set_gradient_checkpointing(True, every_n_layers=2)
    model.train()

    stats = _install_checkpoint_spy(monkeypatch)
    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out = model(token_ids=ids, num_loops=2)
    loss = (
        out["logits"].sum()
        + out["prelude_aux_loss"].sum()
        + out["core_aux_loss"].sum()
        + out["coda_aux_loss"].sum()
    )
    loss.backward()

    # With route_replay=False, core segments are checkpointed (ceil(4/2)=2 per loop -> 4 core).
    # With route_replay=True, each loop step is a single checkpoint (1 per loop -> 2 core)
    # while inner segment checkpointing is suppressed so max_depth stays 1.
    # Plus (2 * num_loops - 1) = 3 ELR wrapper checkpoints (1 entry for loop 2 + 2 adaptive_delta).
    core_calls = 2 if route_replay else 2 * math.ceil(4 / 2)
    wrapper_calls = 2 * 2 - 1
    expected_calls = math.ceil(2 / 2) + core_calls + wrapper_calls + math.ceil(2 / 2)
    assert stats["max_depth"] == 1
    assert stats["calls"] == expected_calls


def test_single_level_checkpointing_non_looped_3stage_depth_and_call_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-looped 3-stage model checkpoints at max_depth==1 with exact ceil calls."""
    model = _build_3stage_model(
        prelude_layers=3, core_layers=4, coda_layers=3, looped=False, use_moe=False
    )
    model.set_gradient_checkpointing(True, every_n_layers=2)
    model.train()

    stats = _install_checkpoint_spy(monkeypatch)
    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out = model(token_ids=ids)
    out["logits"].sum().backward()

    expected_calls = math.ceil(3 / 2) + math.ceil(4 / 2) + math.ceil(3 / 2)
    assert stats["max_depth"] == 1
    assert stats["calls"] == expected_calls


@pytest.mark.parametrize("use_moe", [False, True])
@pytest.mark.parametrize("num_loops", [1, 2])
def test_segment_checkpointing_numerical_equivalence_outputs_and_grads(
    use_moe: bool, num_loops: int
) -> None:
    """Checkpointed forward outputs (logits + aux_loss) and all param grads match uncheckpointed."""
    plain = _build_3stage_model(
        prelude_layers=2, core_layers=4, coda_layers=2, looped=True, use_moe=use_moe, seed=77
    )
    ckpt = _build_3stage_model(
        prelude_layers=2, core_layers=4, coda_layers=2, looped=True, use_moe=use_moe, seed=77
    )
    ckpt.load_state_dict(plain.state_dict())

    plain.set_gradient_checkpointing(False)
    ckpt.set_gradient_checkpointing(True, every_n_layers=2)
    plain.train()
    ckpt.train()

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out_plain = plain(token_ids=ids, num_loops=num_loops)
    out_ckpt = ckpt(token_ids=ids, num_loops=num_loops)

    torch.testing.assert_close(out_ckpt["logits"], out_plain["logits"], atol=1e-5, rtol=1e-5)
    loss_plain = out_plain["logits"].sum()
    loss_ckpt = out_ckpt["logits"].sum()
    if use_moe:
        for key in ("prelude_aux_loss", "core_aux_loss", "coda_aux_loss"):
            torch.testing.assert_close(out_ckpt[key], out_plain[key], atol=1e-5, rtol=1e-5)
            loss_plain = loss_plain + out_plain[key].sum()
            loss_ckpt = loss_ckpt + out_ckpt[key].sum()

    loss_plain.backward()
    loss_ckpt.backward()

    for (name, p_plain), (_, p_ckpt) in zip(
        plain.named_parameters(), ckpt.named_parameters(), strict=True
    ):
        if p_plain.grad is None:
            assert p_ckpt.grad is None, f"Unexpected grad for {name}"
            continue
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(
            p_ckpt.grad, p_plain.grad, atol=1e-5, rtol=1e-5, msg=f"Grad mismatch on {name}"
        )


@pytest.mark.parametrize(
    ("config_rel", "is_looped"),
    [
        ("configs/models/helion_7b/dense_looped_k1_8.yaml", True),
        ("configs/models/helion_7b/dense.yaml", False),
        ("configs/models/helion_7b/moe_e17_looped_k1_8.yaml", True),
    ],
)
def test_can_checkpoint_on_real_7b_models_on_meta_device(
    config_rel: str, is_looped: bool
) -> None:
    """SegmentCheckpointer.can_checkpoint is True on stages and False on root and single layers."""
    cfg_path = _REPO_ROOT / config_rel
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)

    with torch.device("meta"):
        model = GraphModule(spec, level="model", block_defs=blocks)

    assert SegmentCheckpointer.can_checkpoint(model) is False

    if is_looped:
        assert SegmentCheckpointer.can_checkpoint(model.prelude) is True
        assert SegmentCheckpointer.can_checkpoint(model.core.block) is True
        assert SegmentCheckpointer.can_checkpoint(model.coda) is True
        stage_sample = model.core.block
    else:
        # Non-looped 7B dense: check stage GraphModules (prelude/core/coda or layers).
        stage_modules = [
            getattr(model, name)
            for name in ("prelude", "core", "coda", "layers")
            if hasattr(model, name) and isinstance(getattr(model, name), GraphModule)
        ]
        assert len(stage_modules) >= 1
        for stage in stage_modules:
            assert SegmentCheckpointer.can_checkpoint(stage) is True
        stage_sample = stage_modules[0]

    # Individual transformer_layer blocks inside a stage must return False.
    individual_layers = [
        mod
        for mod in stage_sample.modules()
        if isinstance(mod, GraphModule) and mod is not stage_sample
    ]
    assert len(individual_layers) >= 1
    for layer_mod in individual_layers[:3]:
        assert SegmentCheckpointer.can_checkpoint(layer_mod) is False


def test_direct_init_and_override_prevent_double_checkpointing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct GraphModule(use_gradient_checkpointing=True) stays max_depth=1; False overrides."""
    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 2,
            "effective_depth": 2,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "layer": {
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
            "stage": {
                "inputs": {"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
                "sequence": [{"name": "l0", "type": "layer", "stack": 2}],
                "outputs": {
                    "tokens": {
                        "from": "l0.tokens",
                        "shape": ["B", "T", "D"],
                        "dtype": "floating",
                    }
                },
            },
        },
        "models": {
            "m": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "s0", "type": "stage", "use_gradient_checkpointing": True},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": True},
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits",
                        "shape": ["B", "T", "V"],
                        "dtype": "floating",
                    }
                },
            }
        },
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    model = GraphModule(spec, level="model", block_defs=blocks, use_gradient_checkpointing=True)
    model.train()
    ids = torch.randint(0, 32, (2, 4), dtype=torch.int64)

    stats = _install_checkpoint_spy(monkeypatch)
    model(ids)["logits"].sum().backward()
    assert stats["max_depth"] == 1

    stats["max_depth"] = 0
    stats["calls"] = 0
    model.set_gradient_checkpointing(True, every_n_layers=2)
    model.zero_grad()
    model(ids)["logits"].sum().backward()
    assert stats["max_depth"] == 1
    assert stats["calls"] == 1

    stats["max_depth"] = 0
    stats["calls"] = 0
    model.set_gradient_checkpointing(False)
    model.zero_grad()
    model(ids)["logits"].sum().backward()
    assert stats["max_depth"] == 0
    assert stats["calls"] == 0
