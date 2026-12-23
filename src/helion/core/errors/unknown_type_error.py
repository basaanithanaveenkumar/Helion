"""Error raised when looking up an unknown registered type."""

from helion.core.errors.node_error import NodeError


class UnknownTypeError(NodeError):
    """Raised when a requested component type is not registered."""
