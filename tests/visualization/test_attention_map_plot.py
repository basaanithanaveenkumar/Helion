"""Unit tests for AttentionMapPlot visualizer (docs/specs/llm_pretrain.md §5 M4)."""

from pathlib import Path

import pytest
import torch

from helion.core.registry import VISUALIZERS
from helion.visualization.attention_map_plot import AttentionMapPlot

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_attention_map_plot_registry_and_4d_2d_renders(tmp_path: Path) -> None:
    """Requirement: M4 VISUALIZERS — registered as 'attention_map_plot'; renders 4D & 2D maps."""
    assert VISUALIZERS.get("attention_map_plot") is AttentionMapPlot
    plotter = VISUALIZERS.build({"type": "attention_map_plot"})

    torch.manual_seed(42)
    causal_2d = torch.tril(torch.ones((6, 6), dtype=torch.float32))
    causal_2d = causal_2d / causal_2d.sum(dim=-1, keepdim=True)
    weights_4d = causal_2d.unsqueeze(0).unsqueeze(0).repeat(2, 3, 1, 1)

    path_4d = plotter.render(
        attention_weights=weights_4d,
        output_path=tmp_path / "attn_4d.png",
        head_index=1,
    )
    assert path_4d.is_file()
    assert path_4d.read_bytes().startswith(_PNG_SIGNATURE)

    path_2d = plotter.render(
        attention_weights=causal_2d,
        output_path=tmp_path / "attn_2d.png",
    )
    assert path_2d.is_file()
    assert path_2d.read_bytes().startswith(_PNG_SIGNATURE)


def test_attention_map_plot_invalid_shape_or_head(tmp_path: Path) -> None:
    """Requirement: M4 AttentionMapPlot — rejects invalid tensor rank or out-of-bounds head."""
    plotter = AttentionMapPlot()
    with pytest.raises((ValueError, IndexError)):
        plotter.render(torch.ones(5), output_path=tmp_path / "bad_1d.png")

    weights_4d = torch.ones((1, 2, 4, 4), dtype=torch.float32)
    with pytest.raises((ValueError, IndexError)):
        plotter.render(weights_4d, output_path=tmp_path / "bad_head.png", head_index=5)
