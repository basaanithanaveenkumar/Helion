"""Unit tests for Helion's strict commercial LicensePolicy."""

from pathlib import Path

import pytest

from helion.core.errors import LicenseViolationError, NodeError
from helion.data.licensing.license_policy import LicensePolicy

POLICY_YAML = Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"


def test_license_violation_error_inherits_from_node_error() -> None:
    """Spec §5 (LicensePolicy): LicenseViolationError subclasses NodeError."""
    assert issubclass(LicenseViolationError, NodeError)


def test_from_yaml_loads_and_normalizes_aliases() -> None:
    """Spec §1 & §5 (LicensePolicy): from_yaml loads policy and normalizes case/aliases."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)

    assert policy.normalize("  Apache 2.0  ") == "apache-2.0"
    assert policy.normalize("APACHE2") == "apache-2.0"
    assert policy.normalize("CC0-1.0") == "cc0"
    assert policy.normalize("Public Domain") == "public-domain"
    assert policy.normalize("ODC-By-1.0") == "odc-by"
    assert policy.normalize("CC-BY-3.0") == "cc-by-4.0"
    assert policy.normalize("BSD-3") == "bsd-3-clause"
    assert policy.normalize("PDDL-1.0") == "pddl"


@pytest.mark.parametrize(
    "allowed_group",
    [
        ["mit"],
        ["Apache 2.0", "BSD-2", "BSD-3-Clause"],
        ["cc0-1.0", "public domain", "unlicense", "0bsd"],
        ["isc", "zlib", "pddl-1.0"],
        ["ODC-By 1.0", "CC-BY-4.0"],
    ],
)
def test_is_allowed_and_assert_allowed_accept_permissive_licenses(
    allowed_group: list[str],
) -> None:
    """Spec §1 & §5 (LicensePolicy): permissive commercial licenses pass allowlist checks."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    assert policy.is_allowed(allowed_group) is True
    policy.assert_allowed(allowed_group, source_name="unit_test_dataset")


@pytest.mark.parametrize(
    "disallowed_group",
    [
        [],
        [""],
        ["   "],
        ["unknown"],
        ["gated"],
        ["gpl-2.0"],
        ["GPL-3.0-only"],
        ["agpl-3.0"],
        ["lgpl-2.1"],
        ["cc-by-sa-4.0"],
        ["cc-by-nc-4.0"],
        ["cc-by-nc-sa-4.0"],
        ["non-commercial-research"],
        ["proprietary-custom"],
        ["mit", "gpl-3.0"],  # mixed permissive + copyleft must be rejected
        ["apache-2.0", "unknown"],
    ],
)
def test_strict_rejection_of_empty_unknown_copyleft_nc_sa_and_gated(
    disallowed_group: list[str],
) -> None:
    """Spec §1 & §5 (LicensePolicy): empty, unknown, GPL, NC, SA, and gated raise error."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    assert policy.is_allowed(disallowed_group) is False
    with pytest.raises(LicenseViolationError):
        policy.assert_allowed(disallowed_group, source_name="blocked_source")


def test_requires_attribution_tracks_odc_by_and_cc_by() -> None:
    """Spec §5 (LicensePolicy): requires_attribution flags ODC-By and CC-BY licenses."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    assert policy.requires_attribution(["ODC-By-1.0"]) is True
    assert policy.requires_attribution(["CC-BY"]) is True
    assert policy.requires_attribution(["mit", "cc-by-4.0"]) is True
    assert policy.requires_attribution(["mit", "apache-2.0", "cc0"]) is False
