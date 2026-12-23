"""Error raised when a dataset or record violates the commercial license policy."""

from helion.core.errors.node_error import NodeError


class LicenseViolationError(NodeError):
    """Raised when a dataset or record license is disallowed or missing."""
