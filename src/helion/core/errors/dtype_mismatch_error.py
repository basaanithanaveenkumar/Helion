"""Error raised when tensor dtype family disagrees with a port contract."""

from helion.core.errors.node_error import NodeError


class DTypeMismatchError(NodeError):
    """Raised when a tensor dtype family differs from the port declaration."""
