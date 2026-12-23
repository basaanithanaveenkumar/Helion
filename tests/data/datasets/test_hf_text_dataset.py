"""Offline config and license-gating tests for HfTextDataset (zero network calls)."""

from pathlib import Path

import pydantic
import pytest
import yaml

from helion.core.errors import ConfigSchemaError, LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets.dataset_spec import DatasetSpec
from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs" / "data"
POLICY_YAML = CONFIGS_DIR / "license_policy.yaml"
DATASETS_DIR = CONFIGS_DIR / "datasets"


def test_hf_text_registered_in_datasets_registry() -> None:
    """Spec §5 (HfTextDataset): HfTextDataset is registered in DATASETS under 'hf_text'."""
    assert "hf_text" in DATASETS
    assert DATASETS.get("hf_text") is HfTextDataset


def test_dataset_spec_forbids_unknown_extra_fields() -> None:
    """Spec §5 (DatasetSpec): DatasetSpec inherits StrictModel and rejects unknown keys."""
    spec = DatasetSpec(name="clean_ds", hf_repo="org/repo", license="mit")
    assert spec.domain == "english"

    with pytest.raises(pydantic.ValidationError):
        DatasetSpec(
            name="bad_ds",
            hf_repo="org/repo",
            license="mit",
            undocumented_option=True,  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    "bad_license",
    ["", "unknown", "gated", "gpl-3.0", "agpl-3.0", "cc-by-nc-4.0", "cc-by-sa-4.0"],
)
def test_hf_text_dataset_init_rejects_disallowed_licenses_offline(bad_license: str) -> None:
    """Spec §1 & §5 (HfTextDataset): disallowed licenses raise LicenseViolationError at init."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    with pytest.raises(LicenseViolationError):
        HfTextDataset(
            name="blocked_hf",
            hf_repo="org/blocked",
            license=bad_license,
            policy=policy,
        )


def test_the_stack_dedup_python_yaml_raises_license_violation_error() -> None:
    """Spec §1 & §5 (HfTextDataset): gated the_stack_dedup_python.yaml is blocked by policy."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    stack_yaml = DATASETS_DIR / "the_stack_dedup_python.yaml"
    assert stack_yaml.is_file()

    with pytest.raises(LicenseViolationError):
        HfTextDataset.from_yaml(stack_yaml, policy=policy)


def test_all_enabled_dataset_yamls_build_cleanly_offline() -> None:
    """Spec §5 (HfTextDataset): every enabled dataset YAML passes schema and license checks."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    yaml_files = sorted(DATASETS_DIR.glob("*.yaml"))
    assert len(yaml_files) >= 4

    enabled_count = 0
    for yaml_path in yaml_files:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        spec = DatasetSpec(**raw)
        if not spec.enabled:
            with pytest.raises(LicenseViolationError):
                HfTextDataset.from_yaml(yaml_path, policy=policy)
            continue

        enabled_count += 1
        dataset = HfTextDataset.from_yaml(yaml_path, policy=policy)
        assert dataset.spec.name == spec.name
        assert policy.is_allowed([dataset.spec.license]) is True
        if policy.requires_attribution([dataset.spec.license]):
            assert dataset.spec.requires_attribution is True

    assert enabled_count >= 3


def test_from_yaml_rejects_duplicate_keys_or_unknown_fields(tmp_path: Path) -> None:
    """Spec §5 (HfTextDataset): malformed dataset YAML raises ConfigSchemaError or ValueError."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    bad_yaml = tmp_path / "extra_field.yaml"
    bad_yaml.write_text(
        "type: hf_text\nname: x\nhf_repo: a/b\nlicense: mit\nextra_bogus: 1\n",
        encoding="utf-8",
    )
    with pytest.raises((ConfigSchemaError, pydantic.ValidationError, ValueError)):
        HfTextDataset.from_yaml(bad_yaml, policy=policy)
