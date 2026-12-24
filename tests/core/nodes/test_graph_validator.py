"""Unit tests for Section 9.6 GraphValidator covering all 11 exceptions and v4-pro MoE YAML."""

from typing import Any

import pytest

import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
import helion.nn.models.llm.helion_lm  # noqa: F401
from helion.core.errors import (
    ConfigSchemaError,
    CycleError,
    DTypeMismatchError,
    DuplicateNameError,
    HierarchyError,
    MissingInputError,
    OutputContractError,
    ShapeMismatchError,
    UnexpectedInputError,
    UnknownReferenceError,
    UnknownTypeError,
)
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.core.registry import Registry

_FLT_3D = {"shape": ["B", "T", "D"], "dtype": "floating"}
_IDS_2D = {"shape": ["B", "T"], "dtype": "int64"}
_FIXED_32_BLOCKS: dict[str, dict[str, Any]] = {
    "fixed_32_block": {
        "inputs": {"x": {"shape": ["B", 32], "dtype": "floating"}},
        "nodes": {"norm": {"type": "rms_norm", "dim": 32, "inputs": {"tokens": "x"}}},
        "outputs": {"y": {"from": "norm.output", "shape": ["B", 32], "dtype": "floating"}},
    }
}
_INVALID_GRAPH_CASES: list[tuple[dict[str, Any], str, str, type[Exception], str]] = [
    (
        {"unknown_top_key": True, "nodes": {"n": {"type": "rms_norm", "dim": 8}}},
        "block", "blk_schema", ConfigSchemaError, "blk_schema",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"mystery": {"type": "unregistered_node_xyz", "inputs": {"tokens": "x"}}}},
        "block", "blk_unknown", UnknownTypeError, "blk_unknown.mystery",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"bare_norm": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "x"}}}},
        "model", "mdl_hier", HierarchyError, "mdl_hier.bare_norm",
    ),
    (
        {"inputs": {}, "direct_layers": ["embed"],
         "nodes": {"embed": {"type": "token_embedding", "vocab_size": 32, "model_dim": 8}}},
        "model", "mdl_missing", MissingInputError, "mdl_missing.embed",
    ),
    (
        {"inputs": {"ids": _IDS_2D}, "direct_layers": ["embed"],
         "nodes": {"embed": {"type": "token_embedding", "vocab_size": 32, "model_dim": 8,
                             "inputs": {"input_ids": "ids", "undeclared_port": "ids"}}}},
        "model", "mdl_unexp", UnexpectedInputError, "mdl_unexp.embed",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"norm": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "ghost.output"}},
                   "passthru": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "x"}}}},
        "block", "blk_ref", UnknownReferenceError, "blk_ref.norm",
    ),
    (
        {"inputs": {},
         "nodes": {"left": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "right.output"}},
                   "right": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "left.output"}}}},
        "block", "blk_cycle", CycleError, "blk_cycle",
    ),
    (
        {"inputs": {"flat": {"shape": ["B", "T"], "dtype": "floating"}},
         "nodes": {"head": {"type": "causal_lm_head", "model_dim": 8, "vocab_size": 32,
                            "inputs": {"hidden_states": "flat"}}}},
        "model", "mdl_shape", ShapeMismatchError, "mdl_shape.head",
    ),
    (
        {"inputs": {"x": {"shape": ["B", 64], "dtype": "floating"}},
         "nodes": {"blk": {"type": "fixed_32_block", "inputs": {"x": "x"}}}},
        "model", "mdl_int_dim", ShapeMismatchError, "mdl_int_dim.blk",
    ),
    (
        {"inputs": {"bad_dt": {"shape": ["B", "T", "D"], "dtype": "int64"}},
         "nodes": {"head": {"type": "causal_lm_head", "model_dim": 8, "vocab_size": 32,
                            "inputs": {"hidden_states": "bad_dt"}}}},
        "model", "mdl_dtype", DTypeMismatchError, "mdl_dtype.head",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"head": {"type": "causal_lm_head", "model_dim": 8, "vocab_size": 32,
                            "inputs": {"hidden_states": "x"}}},
         "outputs": {
             "logits": {"from": "head.logits", "shape": ["B", "V"], "dtype": "floating"},
         }},
        "model", "mdl_out_shape", ShapeMismatchError, "mdl_out_shape",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"head": {"type": "causal_lm_head", "model_dim": 8, "vocab_size": 32,
                            "inputs": {"hidden_states": "x"}}},
         "outputs": {
             "logits": {"from": "head.logits", "shape": ["B", "T", "V"], "dtype": "int64"},
         }},
        "model", "mdl_out_dtype", DTypeMismatchError, "mdl_out_dtype",
    ),
    (
        {"inputs": {"x": _FLT_3D},
         "nodes": {"norm": {"type": "rms_norm", "dim": 8, "inputs": {"tokens": "x"}}},
         "outputs": {"tokens": _FLT_3D}},
        "block", "blk_out", OutputContractError, "blk_out",
    ),
    (
        {"inputs": {"x": {"shape": ["B", 32], "dtype": "floating"}},
         "nodes": {"blk": {"type": "fixed_32_block", "repeat": 1, "collect": ["y"],
                           "inputs": {"x": "x"}}}},
        "model", "mdl_col_rep1", ConfigSchemaError, "mdl_col_rep1.blk",
    ),
]


def test_duplicate_name_error_in_node_registry() -> None:
    """Requirement: §9.6 (3/11) DuplicateNameError — duplicate node type registration fails."""
    reg = Registry("graph_blocks_test")

    @reg.register("tiny_block")
    class _First:
        pass

    with pytest.raises(DuplicateNameError, match="tiny_block"):

        @reg.register("tiny_block")
        class _Second:
            pass


@pytest.mark.parametrize(
    ("spec", "level", "node_path", "expected_exc", "expected_path_fragment"),
    _INVALID_GRAPH_CASES,
)
def test_graph_validator_raises_exact_section_9_6_exceptions(
    spec: dict[str, Any],
    level: str,
    node_path: str,
    expected_exc: type[Exception],
    expected_path_fragment: str,
) -> None:
    """Requirement: §9.6 — invalid graphs raise exact NodeError subclass naming node path."""
    validator = GraphValidator(_FIXED_32_BLOCKS)
    with pytest.raises(expected_exc) as exc_info:
        validator.validate(spec, level=level, node_path=node_path)
    assert expected_path_fragment in str(exc_info.value)


def test_graph_validator_validates_deepseek_v4_pro_moe_with_block_defs() -> None:
    """Requirement: §9.3 & §9.6 — validates configs/blocks/*.yaml and deepseek_v4_pro_moe.yaml."""
    runner = RecipeRunner()
    block_defs = runner.load_block_defs()
    assert {"dense_decoder_block", "moe_decoder_block", "example"}.issubset(block_defs.keys())

    validator = GraphValidator(block_defs)
    for blk_name in ("dense_decoder_block", "moe_decoder_block"):
        assert validator.validate(block_defs[blk_name], level="block", node_path=blk_name) == [
            "block"
        ]
    assert validator.validate(block_defs["example"], level="block", node_path="example") == [
        "attn_norm",
        "self_attn",
        "residual",
    ]

    v4_raw = runner.load_yaml("configs/models/deepseek_v4_pro_moe.yaml")
    model_name, v4_spec, merged = SequentialModelExpander().expand(v4_raw, block_defs)
    order = GraphValidator(merged).validate(v4_spec, level="model", node_path=model_name)
    assert order == ["embed", "dense_layers", "moe_layers", "final_norm", "lm_head", "mtp_head"]
