"""Error raised when registering a duplicate name."""

from helion.core.errors.node_error import NodeError


class DuplicateNameError(NodeError):
    """Raised when a component name is registered more than once."""
