"""Unit tests for GradientFlowPlot visualizer (docs/specs/llm_pretrain.md §5 M4)."""

from pathlib import Path

from helion.core.registry import VISUALIZERS
from helion.visualization.gradient_flow_plot import GradientFlowPlot

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_gradient_flow_plot_registry_and_png_render(tmp_path: Path) -> None:
    """Requirement: M4 VISUALIZERS — registered as 'gradient_flow_plot' and writes valid PNG."""
    assert VISUALIZERS.get("gradient_flow_plot") is GradientFlowPlot
    plotter = VISUALIZERS.build({"type": "gradient_flow_plot"})

    output_path = tmp_path / "plots" / "gradient_flow.png"
    param_norms = {
        "embedding.weight": 0.12,
        "layers.0.attn.q_proj.weight": 0.45,
        "layers.1.ffn.down.weight": 0.28,
        "head.proj.weight": 0.67,
    }
    saved = plotter.render(param_norms=param_norms, output_path=output_path, title="Smoke Grads")
    assert saved == output_path
    assert saved.is_file()
    raw = saved.read_bytes()
    assert raw.startswith(_PNG_SIGNATURE)
    assert len(raw) > 200


def test_gradient_flow_plot_empty_dict_renders_cleanly(tmp_path: Path) -> None:
    """Requirement: M4 GradientFlowPlot — handles empty param_norms dict without crashing."""
    plotter = GradientFlowPlot()
    output_path = tmp_path / "empty_grad_flow.png"
    saved = plotter.render(param_norms={}, output_path=output_path)
    assert saved.is_file()
    assert saved.read_bytes().startswith(_PNG_SIGNATURE)
