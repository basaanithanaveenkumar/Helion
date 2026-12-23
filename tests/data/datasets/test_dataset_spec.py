"""Unit tests for DatasetSpec configuration model."""

import pytest
from pydantic import ValidationError

from helion.data.datasets.dataset_spec import DatasetSpec


def test_dataset_spec_valid_creation_and_defaults() -> None:
    """DatasetSpec populates expected defaults when required fields are supplied."""
    spec = DatasetSpec(name="fineweb_edu", license="ODC-By-1.0")
    assert spec.type == "hf_text"
    assert spec.name == "fineweb_edu"
    assert spec.split == "train"
    assert spec.text_field == "text"
    assert spec.domain == "english"
    assert spec.license == "ODC-By-1.0"
    assert spec.requires_attribution is False
    assert spec.enabled is True
    assert spec.filters == {}
    assert spec.hf_repo is None
    assert spec.subset is None
    assert spec.data_dir is None
    assert spec.license_field is None
    assert spec.path is None


def test_dataset_spec_rejects_extra_and_missing_fields() -> None:
    """StrictModel extra='forbid' rejects unknown fields and missing required keys."""
    with pytest.raises(ValidationError):
        DatasetSpec(
            name="bad",
            license="MIT",
            unexpected_option=True,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        DatasetSpec(name="missing_license")  # type: ignore[call-arg]
