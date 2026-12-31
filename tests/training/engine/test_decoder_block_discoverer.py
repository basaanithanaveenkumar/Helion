"""Unit tests for DecoderBlockDiscoverer on tiny stubs and real 7B models."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.training.engine.decoder_block_discoverer import DecoderBlockDiscoverer


class _TinyAtomicBlock(nn.Module):
    """Minimal atomic decoder block with norm, attn, ffn/mlp, and modulator."""

    def __init__(self, dim: int = 8, use_mlp: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.Linear(dim, dim, bias=False)
        if use_mlp:
            self.mlp = nn.Linear(dim, dim, bias=False)
        else:
            self.ffn = nn.Linear(dim, dim, bias=False)
        self.elr_modulator = nn.Linear(dim, dim, bias=False)


class _TinyLoopCore(nn.Module):
    """Minimal looped core with shared ELR runner params and atomic blocks."""

    def __init__(self, dim: int = 8, num_blocks: int = 2) -> None:
        super().__init__()
        self.max_loops = 4
        self.loop_conditioner = nn.Linear(dim, dim, bias=False)
        self.entry_modulation = nn.Linear(dim, dim, bias=False)
        self.adaptive_delta = nn.Linear(dim, dim, bias=False)
        self.block = nn.ModuleList(
            [_TinyAtomicBlock(dim, use_mlp=(i % 2 == 1)) for i in range(num_blocks)]
        )


class _TinyLoopedStub(nn.Module):
    """Minimal ELR-style looped model for fast CPU unit tests."""

    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.prelude = nn.ModuleList([_TinyAtomicBlock(dim)])
        self.core = _TinyLoopCore(dim, num_blocks=2)
        self.coda = nn.ModuleList([_TinyAtomicBlock(dim)])
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)


def _build_meta_model(config_path: str) -> nn.Module:
    """Build a Helion YAML model on the meta device without allocating memory."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)
    with torch.device("meta"):
        return GraphModule(spec, level="model", block_defs=blocks)


def test_unique_params_deduplicates_preserving_order() -> None:
    """unique_params returns each distinct Parameter once in discovery order."""
    m1 = nn.Linear(4, 4, bias=False)
    m2 = nn.Linear(4, 4, bias=False)
    m2.weight = m1.weight
    m3 = nn.Linear(4, 4, bias=False)

    params = DecoderBlockDiscoverer.unique_params([m1, m2, m3])
    assert len(params) == 2
    assert params[0] is m1.weight
    assert params[1] is m3.weight


def test_stub_discover_embed_head_macro_and_atomic_blocks() -> None:
    """Discoverer extracts embed/head, macro stages, atomic blocks, and runner params."""
    model = _TinyLoopedStub()
    embed_params, head_params = DecoderBlockDiscoverer.discover_embed_and_head(model)
    assert id(model.embed.weight) in {id(p) for p in embed_params}
    assert id(model.lm_head.weight) in {id(p) for p in head_params}

    macro = DecoderBlockDiscoverer.discover_macro_stages(model)
    assert [name for name, _ in macro] == ["prelude", "core", "coda"]

    blocks, core_indices, runner_params = DecoderBlockDiscoverer.discover_decoder_blocks(model)
    assert len(blocks) == 4
    assert core_indices == {1, 2}

    runner_ids = {id(p) for p in runner_params}
    for sub in (
        model.core.loop_conditioner,
        model.core.entry_modulation,
        model.core.adaptive_delta,
    ):
        assert id(sub.weight) in runner_ids

    covered = {id(p) for _, ps in blocks for p in ps} | runner_ids
    covered |= {id(p) for p in embed_params} | {id(p) for p in head_params}
    all_ids = {id(p) for p in model.parameters()}
    assert covered == all_ids


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/models/helion_7b/dense_looped_k1_8.yaml",
        "configs/models/helion_7b/moe_e17_looped_k1_8.yaml",
    ],
)
def test_7b_looped_models_discover_56_atomic_blocks_and_full_coverage(config_path: str) -> None:
    """Real 7B Dense & MoE models yield 56 blocks, core 14..41, 12,720,640 runner params."""
    model = _build_meta_model(config_path)
    blocks, core_indices, runner_params = DecoderBlockDiscoverer.discover_decoder_blocks(model)
    embed_params, head_params = DecoderBlockDiscoverer.discover_embed_and_head(model)

    assert len(blocks) == 56
    assert core_indices == set(range(14, 42))
    assert sum(p.numel() for p in runner_params) == 12_720_640

    covered_ids = {id(p) for _, ps in blocks for p in ps}
    covered_ids |= {id(p) for p in runner_params}
    covered_ids |= {id(p) for p in embed_params}
    covered_ids |= {id(p) for p in head_params}
    all_ids = {id(p) for p in model.parameters()}
    assert covered_ids == all_ids
