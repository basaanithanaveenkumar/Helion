"""Error raised when a node contains a hierarchy level it must not."""

from helion.core.errors.node_error import NodeError


class HierarchyError(NodeError):
    """Raised when a node contains a forbidden hierarchy level (e.g. unlisted layer in model)."""
