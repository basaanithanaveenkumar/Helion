"""Error raised when node dependencies form a cycle."""

from helion.core.errors.node_error import NodeError


class CycleError(NodeError):
    """Raised when a block, model, loss, or pipeline graph contains a dependency loop."""
