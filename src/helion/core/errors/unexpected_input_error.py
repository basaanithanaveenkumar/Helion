"""Error raised when an undeclared input is supplied to a node."""

from helion.core.errors.node_error import NodeError


class UnexpectedInputError(NodeError):
    """Raised when an input name is not declared by the target node contract."""
