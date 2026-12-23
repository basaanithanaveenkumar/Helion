"""Error raised when node return values violate declared output ports."""

from helion.core.errors.node_error import NodeError


class OutputContractError(NodeError):
    """Raised when returned keys or tuple items differ from the declared output ports."""
