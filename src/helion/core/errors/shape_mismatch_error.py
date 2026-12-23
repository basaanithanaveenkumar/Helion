"""Error raised when tensor rank or symbolic dimension disagrees with a port contract."""

from helion.core.errors.node_error import NodeError


class ShapeMismatchError(NodeError):
    """Raised when a tensor rank or size differs from the declared or connected port."""
