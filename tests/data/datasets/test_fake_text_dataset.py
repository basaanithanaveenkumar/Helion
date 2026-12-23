"""Unit tests for Helion's offline FakeTextDataset ('local_text')."""

import json
from pathlib import Path

import pytest

from helion.core.errors import LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets.fake_text_dataset import FakeTextDataset
from helion.data.licensing.license_policy import LicensePolicy

POLICY_YAML = Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"


def test_local_text_registered_in_datasets_registry() -> None:
    """Spec §5 (FakeTextDataset): FakeTextDataset is registered in DATASETS as 'local_text'."""
    assert "local_text" in DATASETS
    assert DATASETS.get("local_text") is FakeTextDataset


def test_reads_txt_file_deterministically_and_re_iterates(tmp_path: Path) -> None:
    """Spec §5 (FakeTextDataset): reads local .txt documents offline with exact byte counts."""
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("First local document.\nSecond line UTF-8 🚀.\n", encoding="utf-8")

    ds = FakeTextDataset(
        name="toy_txt",
        path=txt_file,
        domain="english",
        license="mit",
        policy=LicensePolicy.from_yaml(POLICY_YAML),
    )
    first_pass = list(ds)
    second_pass = list(ds)

    assert len(first_pass) >= 1
    assert first_pass == second_pass
    for rec in first_pass:
        assert set(rec.keys()) >= {"text", "domain", "source", "num_bytes"}
        assert rec["domain"] == "english"
        assert rec["source"] == "toy_txt"
        assert rec["num_bytes"] == len(rec["text"].encode("utf-8"))


def test_reads_jsonl_with_custom_text_field_and_license_filter(tmp_path: Path) -> None:
    """Spec §5 (FakeTextDataset): filters .jsonl records by per-record license_field."""
    jsonl_file = tmp_path / "code.jsonl"
    rows = [
        {"code_body": "def ok_mit(): return 1", "repo_licenses": ["MIT"]},
        {"code_body": "def bad_gpl(): return 2", "repo_licenses": ["GPL-3.0"]},
        {"code_body": "def bad_empty(): return 3", "repo_licenses": []},
        {"code_body": "def ok_apache(): return 4", "repo_licenses": ["Apache-2.0"]},
    ]
    jsonl_file.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    ds = FakeTextDataset(
        name="toy_code",
        path=jsonl_file,
        domain="code",
        license="apache-2.0",
        text_field="code_body",
        license_field="repo_licenses",
        policy=LicensePolicy.from_yaml(POLICY_YAML),
    )
    records = list(ds)
    texts = [r["text"] for r in records]
    assert texts == ["def ok_mit(): return 1", "def ok_apache(): return 4"]
    assert all(r["domain"] == "code" and r["source"] == "toy_code" for r in records)


def test_max_bytes_caps_yielded_volume(tmp_path: Path) -> None:
    """Spec §5 (FakeTextDataset): max_bytes bounds the total bytes yielded offline."""
    jsonl_file = tmp_path / "bounded.jsonl"
    rows = [{"text": f"document number {idx:03d} with payload"} for idx in range(20)]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = FakeTextDataset(name="bounded", path=jsonl_file, license="mit", max_bytes=80)
    records = list(ds)
    total_bytes = sum(r["num_bytes"] for r in records)
    assert 0 < len(records) < 20
    assert total_bytes <= 120  # At most ~max_bytes (exact or stopping on boundary record).


def test_disallowed_license_or_missing_path_raises_error(tmp_path: Path) -> None:
    """Spec §5 (FakeTextDataset): rejects disallowed licenses and missing local files."""
    valid_file = tmp_path / "ok.txt"
    valid_file.write_text("hello", encoding="utf-8")
    policy = LicensePolicy.from_yaml(POLICY_YAML)

    with pytest.raises(LicenseViolationError):
        FakeTextDataset(name="bad_lic", path=valid_file, license="gpl-3.0", policy=policy)

    with pytest.raises(LicenseViolationError):
        FakeTextDataset(name="empty_lic", path=valid_file, license="", policy=policy)

    with pytest.raises((FileNotFoundError, ValueError)):
        list(FakeTextDataset(name="missing", path=tmp_path / "nope.txt", license="mit"))
