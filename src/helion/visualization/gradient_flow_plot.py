"""Bar/line matplotlib renderer for per-layer/parameter gradient flow health."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helion.core.registry import VISUALIZERS


@VISUALIZERS.register("gradient_flow_plot")
class GradientFlowPlot:
    """Renders per-parameter gradient norms to a PNG figure."""

    def render(
        self,
        param_norms: dict[str, float],
        output_path: str | Path,
        title: str = "Gradient Flow",
    ) -> Path:
        """Render gradient norms to ``output_path`` and return the saved ``Path``."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        names = list(param_norms.keys())
        values = [float(param_norms[name]) for name in names]
        fig_w = max(8.0, min(20.0, 0.35 * max(1, len(names)) + 3.0))
        fig, ax = plt.subplots(figsize=(fig_w, 4.5))
        if names:
            ax.bar(range(len(names)), values, color="#2563eb", alpha=0.85)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        else:
            ax.text(0.5, 0.5, "No gradient norms recorded", ha="center", va="center")
            ax.set_xticks([])
        ax.set_ylabel("Gradient L2 Norm")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
