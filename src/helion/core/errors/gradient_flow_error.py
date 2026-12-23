"""Error raised when backward gradient flow detects broken computation graphs."""

from helion.core.errors.node_error import NodeError


class GradientFlowError(NodeError):
    """Raised when trainable parameters receive None or broken gradients."""
