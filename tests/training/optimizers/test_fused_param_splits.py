"""Unit tests for ``FusedParamSplits`` discovery and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.training.optimizers.fused_param_splits import FusedParamSplits

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeQuantizedLinear(nn.Linear):
    """Custom nn.Linear subclass simulating Float8Linear / MXLinear replacement."""


class _ToyTransformerBlock(nn.Module):
    """Minimal module pairing attention and SwiGLU with configurable fusion."""

    def __init__(self, use_fused: bool) -> None:
        super().__init__()
        self.gqa = GroupedQueryAttention(
            model_dim=64,
            num_heads=4,
            num_kv_heads=2,
            use_fused_projections=use_fused,
        )
        self.swa = SlidingWindowAttention(
            model_dim=64,
            num_heads=4,
            num_kv_heads=1,
            window_size=16,
            use_fused_projections=use_fused,
        )
        self.ffn = SwiGLU(
            model_dim=64,
            hidden_dim=128,
            use_fused_projections=use_fused,
        )


def test_discover_finds_exact_splits_for_fused_gqa_swa_and_swiglu() -> None:
    """Discovers (model_dim, kv_dim, kv_dim) on GQA/SWA and (hidden_dim, hidden_dim) on SwiGLU."""
    model = _ToyTransformerBlock(use_fused=True)
    splits = FusedParamSplits.discover(model)

    assert len(splits) == 3
    assert splits[id(model.gqa.qkv_projection.weight)] == (64, 32, 32)
    assert splits[id(model.swa.qkv_projection.weight)] == (64, 16, 16)
    assert splits[id(model.ffn.gate_up.weight)] == (128, 128)


def test_discover_ignores_unfused_modules() -> None:
    """Unfused GQA, SWA, and SwiGLU modules produce an empty split map."""
    model = _ToyTransformerBlock(use_fused=False)
    splits = FusedParamSplits.discover(model)
    assert splits == {}


def test_discover_survives_custom_linear_subclass_replacement() -> None:
    """Swapping qkv_projection/gate_up with a custom nn.Linear subclass still discovers splits."""
    model = _ToyTransformerBlock(use_fused=True)
    model.gqa.qkv_projection = _FakeQuantizedLinear(64, 128, bias=False)
    model.ffn.gate_up = _FakeQuantizedLinear(64, 256, bias=False)

    splits = FusedParamSplits.discover(model)

    assert splits[id(model.gqa.qkv_projection.weight)] == (64, 32, 32)
    assert splits[id(model.swa.qkv_projection.weight)] == (64, 16, 16)
    assert splits[id(model.ffn.gate_up.weight)] == (128, 128)


def test_discover_finds_112_split_params_on_real_7b_meta_model() -> None:
    """Real 7B dense_looped_k1_8 model on meta device yields 56 QKV + 56 gate_up splits."""
    cfg_path = _REPO_ROOT / "configs/models/helion_7b/dense_looped_k1_8.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)

    with torch.device("meta"):
        model = GraphModule(spec, level="model", block_defs=blocks)

    splits = FusedParamSplits.discover(model)
    assert len(splits) == 112

    qkv_count = sum(1 for spec_tuple in splits.values() if len(spec_tuple) == 3)
    gate_up_count = sum(1 for spec_tuple in splits.values() if len(spec_tuple) == 2)
    assert qkv_count == 56
    assert gate_up_count == 56


def test_validate_accepts_valid_2d_splits() -> None:
    """Valid 2D tensor with matching positive slices returns the normalized tuple."""
    param = torch.empty(128, 64)
    assert FusedParamSplits.validate(param, (64, 32, 32)) == (64, 32, 32)


@pytest.mark.parametrize(
    ("shape", "splits"),
    [
        ((128,), (64, 64)),
        ((128, 64), (128,)),
        ((128, 64), ()),
        ((128, 64), (128, 0)),
        ((128, 64), (130, -2)),
        ((128, 64), (64, 32, 16)),
        ((128, 64), (64, 64, 32)),
    ],
)
def test_validate_rejects_invalid_params_or_splits(
    shape: tuple[int, ...],
    splits: tuple[int, ...],
) -> None:
    """validate rejects <2D params, <2 slices, non-positive slices, and mismatched sums."""
    param = torch.empty(shape)
    with pytest.raises(ValueError):
        FusedParamSplits.validate(param, splits)
