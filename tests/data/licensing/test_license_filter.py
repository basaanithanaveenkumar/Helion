"""Unit tests for Helion's per-record LicenseFilter."""

from pathlib import Path

from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy

POLICY_YAML = Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"


def test_license_filter_accepts_all_permissive_record_licenses() -> None:
    """Spec §5 (LicenseFilter): records pass when all entries in license_field are allowed."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    filt = LicenseFilter(policy=policy, license_field="max_stars_repo_licenses")

    assert filt({"max_stars_repo_licenses": ["MIT"]}) is True
    assert filt({"max_stars_repo_licenses": ["Apache 2.0", "BSD-3-Clause"]}) is True
    assert filt({"max_stars_repo_licenses": "mit"}) is True


def test_license_filter_rejects_missing_empty_or_tainted_records() -> None:
    """Spec §5 (LicenseFilter): missing, empty, GPL, SA, NC, or unknown records fail."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    filt = LicenseFilter(policy=policy, license_field="max_stars_repo_licenses")

    assert filt({}) is False
    assert filt({"max_stars_repo_licenses": None}) is False
    assert filt({"max_stars_repo_licenses": []}) is False
    assert filt({"max_stars_repo_licenses": ""}) is False
    assert filt({"max_stars_repo_licenses": ["GPL-3.0"]}) is False
    assert filt({"max_stars_repo_licenses": ["MIT", "AGPL-3.0"]}) is False
    assert filt({"max_stars_repo_licenses": ["CC-BY-NC-4.0"]}) is False
    assert filt({"max_stars_repo_licenses": ["unknown"]}) is False


def test_license_filter_respects_custom_field_and_allowed_override() -> None:
    """Spec §5 (LicenseFilter): allowed_override restricts records to an explicit subset."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    filt = LicenseFilter(
        policy=policy,
        license_field="repo_license",
        allowed_override={"mit", "bsd-2-clause"},
    )

    assert filt({"repo_license": ["MIT"]}) is True
    assert filt({"repo_license": ["BSD-2"]}) is True
    # Apache-2.0 is globally permissive, but excluded by this dataset's allowed_override.
    assert filt({"repo_license": ["Apache-2.0"]}) is False
    assert filt({"repo_license": ["GPL-3.0"]}) is False
