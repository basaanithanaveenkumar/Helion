"""Error raised when a cloud CLI tool is missing or fails."""

from helion.core.errors.node_error import NodeError


class CloudToolError(NodeError):
    """Raised when a required cloud CLI (e.g. gcloud) is missing or fails."""
