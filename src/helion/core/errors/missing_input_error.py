"""Error raised when a required node input is unconnected or absent at runtime."""

from helion.core.errors.node_error import NodeError


class MissingInputError(NodeError):
    """Raised when a required input port is not connected or missing at runtime."""
