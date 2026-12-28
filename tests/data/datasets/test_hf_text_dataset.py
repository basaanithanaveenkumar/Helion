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


def test_jsonl_fallback_handles_arrow_capacity_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """HfTextDataset falls back to streaming gzip JSONL on PyArrow ArrowInvalid CAPACITY errors."""
    import gzip
    import io
    import json
    import sys
    import types

    class ArrowInvalid(Exception):
        pass

    def _failing_load_dataset(*args: object, **kwargs: object) -> object:
        raise ArrowInvalid("CAPACITY: This parser can't support a document that big")

    payload = (
        json.dumps({"text": "def ok(): return 1", "language": "Python", "licenses": ["mit"]})
        + "\n"
        + "{not valid json}\n"
        + json.dumps({"text": "x = 2", "language": "Python", "licenses": ["gpl-3.0"]})
        + "\n"
    ).encode("utf-8")
    gz_bytes = gzip.compress(payload)

    class _FakeFs:
        def glob(self, pattern: str) -> list[str]:
            return ["datasets/org/fake/shard-0000.json.gz"]

        def open(self, path: str, mode: str = "rb") -> io.BytesIO:
            return io.BytesIO(gz_bytes)

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = _failing_load_dataset  # type: ignore[attr-defined]
    fake_hub_mod = types.ModuleType("huggingface_hub")
    fake_hub_mod.HfFileSystem = _FakeFs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_mod)

    policy = LicensePolicy.from_yaml(POLICY_YAML)
    ds = HfTextDataset(
        name="fake_code", hf_repo="org/fake", license="apache-2.0", domain="code",
        license_field="licenses", filters={"language": "Python"}, policy=policy,
    )
    rows = list(ds)
    assert len(rows) == 1
    assert rows[0]["text"] == "def ok(): return 1"
    assert rows[0]["domain"] == "code"


def test_jsonl_fallback_handles_arrow_schema_cast_error_and_skips_seen_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream Arrow null->struct TypeError falls back to json.loads without replaying rows."""
    import gzip
    import io
    import json
    import sys
    import types

    def _failing_load_dataset(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        yield {"text": "row zero already yielded", "meta": None}
        raise TypeError("Couldn't cast array of type struct<type: string, message: string> to null")

    payload = (
        json.dumps({"text": "row zero already yielded", "meta": None})
        + "\n"
        + json.dumps({"text": "row one after cast error", "meta": {"type": "e", "message": "m"}})
        + "\n"
    ).encode("utf-8")
    gz_bytes = gzip.compress(payload)

    class _FakeFs:
        def glob(self, pattern: str) -> list[str]:
            return ["datasets/org/fake/shard-0000.jsonl.gz"]

        def open(self, path: str, mode: str = "rb") -> io.BytesIO:
            return io.BytesIO(gz_bytes)

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = _failing_load_dataset  # type: ignore[attr-defined]
    fake_hub_mod = types.ModuleType("huggingface_hub")
    fake_hub_mod.HfFileSystem = _FakeFs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub_mod)

    policy = LicensePolicy.from_yaml(POLICY_YAML)
    ds = HfTextDataset(
        name="fake_json", hf_repo="org/fake", license="cc-by-4.0", domain="english", policy=policy,
    )
    rows = list(ds)
    assert [r["text"] for r in rows] == ["row zero already yielded", "row one after cast error"]
    assert ds.rows_consumed == 2


def test_unrelated_type_error_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-Arrow TypeError exceptions must still propagate loudly."""
    import sys
    import types

    def _buggy_load_dataset(*args: object, **kwargs: object) -> object:
        raise TypeError("unexpected keyword argument 'bogus'")

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = _buggy_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)

    policy = LicensePolicy.from_yaml(POLICY_YAML)
    ds = HfTextDataset(name="fake_err", hf_repo="org/fake", license="mit", policy=policy)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        list(ds)
