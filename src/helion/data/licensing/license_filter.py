"""Per-record permissive license filter for code and mixed-license corpora."""

from typing import Any

from helion.data.licensing.license_policy import LicensePolicy


class LicenseFilter:
    """Filters individual records using a configurable license metadata field."""

    def __init__(
        self,
        policy: LicensePolicy,
        license_field: str = "max_stars_repo_licenses",
        allowed_override: set[str] | None = None,
    ) -> None:
        """Configure record-level license checking."""
        self.policy = policy
        self.license_field = license_field
        self.allowed_override = (
            {policy.normalize(lic) for lic in allowed_override}
            if allowed_override is not None
            else None
        )

    def __call__(self, record: dict[str, Any]) -> bool:
        """Return True iff the record has non-empty licenses and all pass policy/override."""
        raw = record.get(self.license_field)
        if isinstance(raw, str):
            licenses = [raw] if raw.strip() else []
        elif isinstance(raw, (list, tuple, set)):
            licenses = [str(item) for item in raw if item is not None]
        else:
            return False
        if not self.policy.is_allowed(licenses):
            return False
        if self.allowed_override is not None:
            return all(self.policy.normalize(lic) in self.allowed_override for lic in licenses)
        return True
