"""Attention weight heatmap matplotlib renderer."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import Tensor

from helion.core.registry import VISUALIZERS


@VISUALIZERS.register("attention_map_plot")
class AttentionMapPlot:
    """Renders a causal attention weight matrix ``(B, H, T, T)`` or ``(T, T)`` to PNG."""

    def render(
        self,
        attention_weights: Tensor,
        output_path: str | Path,
        title: str = "Attention Weights",
        head_index: int = 0,
    ) -> Path:
        """Render attention heatmap to ``output_path`` and return the saved ``Path``."""
        weights = attention_weights.detach().float().cpu()
        if weights.ndim == 4:
            if not 0 <= head_index < weights.shape[1]:
                raise IndexError(f"head_index {head_index} out of range for {weights.shape[1]}.")
            matrix = weights[0, head_index].numpy()
        elif weights.ndim == 3:
            if not 0 <= head_index < weights.shape[0]:
                raise IndexError(f"head_index {head_index} out of range for {weights.shape[0]}.")
            matrix = weights[head_index].numpy()
        elif weights.ndim == 2:
            matrix = weights.numpy()
        else:
            raise ValueError(
                f"Expected 2D/3D/4D attention weights, got shape {tuple(weights.shape)}."
            )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.0, 5.5))
        im = ax.imshow(matrix, cmap="viridis", aspect="auto", origin="upper")
        fig.colorbar(im, ax=ax, label="Attention Weight")
        ax.set_xlabel("Key Position")
        ax.set_ylabel("Query Position")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
