"""Unit tests for Section 9.3 LayerExpander norm derivation, op normalization, and wiring."""

from typing import Any

import pytest

import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.layer_expander import LayerExpander


def _base_ops(*, bias: bool = False) -> dict[str, dict[str, Any]]:
    """Return minimal pre/post-norm ops dict with qk_norm, bias, and swiglu_ffn alias."""
    return {
        "norm": {"type": "rms_norm", "eps": 1.0e-6},
        "self_attn": {
            "type": "grouped_query_attention",
            "num_heads": 4,
            "num_kv_heads": 2,
            "is_causal": True,
            "qk_norm": {"type": "rms_norm", "eps": 1.0e-6},
            "bias": bias,
            "dropout": 0.0,
        },
        "ffn": {"type": "swiglu_ffn", "hidden_dim": 32, "bias": bias},
    }


def test_derive_norm_position_pre_post_and_invalid_orders() -> None:
    """Requirement: §9.3 — derives pre/post from operation_order; rejects mixed/sandwich/empty."""
    assert LayerExpander.derive_norm_position(["norm", "self_attn", "norm", "ffn"], "b") == "pre"
    assert (
        LayerExpander.derive_norm_position(
            ["norm", "self_attn", "norm", "cross_attn", "norm", "ffn"], "b"
        )
        == "pre"
    )
    assert LayerExpander.derive_norm_position(["self_attn", "norm", "ffn", "norm"], "b") == "post"
    assert (
        LayerExpander.derive_norm_position(
            ["self_attn", "norm", "cross_attn", "norm", "ffn", "norm"], "b"
        )
        == "post"
    )
    invalid_orders = [
        [],
        ["norm", "norm"],
        ["self_attn", "ffn"],
        ["norm", "self_attn", "ffn", "norm"],
        ["self_attn", "norm", "norm", "ffn"],
        ["norm", "self_attn", "norm", "norm", "ffn", "norm"],
    ]
    for bad_order in invalid_orders:
        with pytest.raises(ConfigSchemaError):
            LayerExpander.derive_norm_position(bad_order, "bad_blk")


def test_expand_stores_derived_norm_position_and_maps_bias_qknorm_rope() -> None:
    """Requirement: §9.3 — expand stores norm_position and maps bias, qk_norm, and RoPE theta."""
    exp = LayerExpander()
    defs: dict[str, Any] = {
        "model_dim": 16,
        "max_seq_len": 64,
        "positional_encoding": {"type": "rope", "theta": 50000.0},
    }
    pre = exp.expand(
        "dense_pre",
        {"operation_order": ["norm", "self_attn", "norm", "ffn"], "ops": _base_ops(bias=True)},
        defs,
    )
    assert pre["norm_position"] == "pre" and "context" not in pre["inputs"]
    assert pre["nodes"]["norm_0"]["dim"] == 16
    attn = pre["nodes"]["self_attn_1"]
    assert attn["use_bias"] is True and "bias" not in attn
    assert attn["use_qk_norm"] is True and "qk_norm" not in attn
    assert attn["use_rope"] is True and attn["rope_base"] == 50000.0 and attn["max_seq_len"] == 64
    ffn = pre["nodes"]["ffn_3"]
    assert ffn["type"] == "swiglu" and ffn["use_bias"] is True and "bias" not in ffn
    assert pre["nodes"]["res_1"]["inputs"] == {"left": "tokens", "right": "self_attn_1.output"}
    assert pre["nodes"]["res_3"]["inputs"] == {"left": "res_1.output", "right": "ffn_3.output"}

    ops_post = _base_ops(bias=False)
    ops_post["self_attn"]["positional_encoding"] = None
    post = exp.expand(
        "dense_post",
        {"operation_order": ["self_attn", "norm", "ffn", "norm"], "ops": ops_post},
        defs,
    )
    assert post["norm_position"] == "post"
    assert post["nodes"]["self_attn_0"]["use_rope"] is False
    assert post["nodes"]["res_0"]["inputs"] == {"left": "tokens", "right": "self_attn_0.output"}
    assert post["nodes"]["res_2"]["inputs"] == {"left": "norm_1.output", "right": "ffn_2.output"}
    assert post["outputs"]["tokens"]["from"] == "norm_3.output"


def test_expand_wires_cross_attn_context_and_moe_aux_loss() -> None:
    """Requirement: §9.3 — cross_attn declares and wires context; moe_ffn exposes aux_loss."""
    exp = LayerExpander()
    ops = _base_ops(bias=False)
    ops["cross_attn"] = {
        "type": "grouped_query_attention",
        "num_heads": 4,
        "num_kv_heads": 2,
        "positional_encoding": {"type": "rope", "theta": 25000.0},
    }
    ops["ffn"] = {
        "type": "moe_ffn",
        "expert_hidden_dim": 16,
        "num_routed_experts": 4,
        "num_shared_experts": 1,
        "top_k": 2,
        "bias": False,
    }
    order = ["norm", "self_attn", "norm", "cross_attn", "norm", "ffn"]
    blk = exp.expand("xdecoder", {"operation_order": order, "ops": ops}, {"model_dim": 16})
    assert blk["norm_position"] == "pre"
    assert blk["inputs"]["context"] == {"shape": ["B", "S", "D"], "dtype": "floating"}
    assert blk["nodes"]["cross_attn_3"]["inputs"] == {
        "tokens": "norm_2.output",
        "context": "context",
    }
    assert blk["nodes"]["cross_attn_3"]["rope_base"] == 25000.0
    assert blk["nodes"]["ffn_5"]["type"] == "deepseek_moe"
    assert blk["nodes"]["ffn_5"]["use_bias"] is False
    assert blk["outputs"]["aux_loss"] == {
        "from": "ffn_5.seq_aux_loss",
        "shape": [],
        "dtype": "floating",
    }


def test_expand_rejects_missing_or_unused_ops_and_invalid_pe() -> None:
    """Requirement: §9.3/§9.6 — missing/unused ops, missing op type, or bad PE raises error."""
    exp = LayerExpander()
    with pytest.raises(ConfigSchemaError):
        exp.expand("empty", {"operation_order": [], "ops": {}}, {"model_dim": 16})
    with pytest.raises(ConfigSchemaError, match="unused"):
        exp.expand(
            "unused_op",
            {"operation_order": ["norm", "self_attn"], "ops": _base_ops()},
            {"model_dim": 16},
        )
    missing_ops = _base_ops()
    del missing_ops["ffn"]
    with pytest.raises(ConfigSchemaError, match="missing"):
        exp.expand(
            "missing_op",
            {"operation_order": ["norm", "self_attn", "norm", "ffn"], "ops": missing_ops},
            {"model_dim": 16},
        )
    bad_pe = _base_ops()
    bad_pe["self_attn"]["positional_encoding"] = "rope"
    with pytest.raises(ConfigSchemaError, match="positional_encoding"):
        exp.expand(
            "bad_pe",
            {"operation_order": ["norm", "self_attn", "norm", "ffn"], "ops": bad_pe},
            {"model_dim": 16},
        )
