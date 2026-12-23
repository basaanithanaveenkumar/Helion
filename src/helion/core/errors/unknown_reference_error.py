"""Error raised when a node reference names an unknown node or port."""

from helion.core.errors.node_error import NodeError


class UnknownReferenceError(NodeError):
    """Raised when a reference points to a missing node, port, or illegal child path."""
