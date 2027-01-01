"""Unit tests for the 130-dataset SFT commercial catalog, license policy, and mixes."""

from collections import Counter
from pathlib import Path

import pytest
import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.license_violation_error import LicenseViolationError
from helion.data.datasets.dataset_spec import DatasetSpec
from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.packing.weighted_dataset_streamer import WeightedDatasetStreamer

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LICENSE_POLICY_PATH = _REPO_ROOT / "configs/data/license_policy.yaml"
_SFT_DIR = _REPO_ROOT / "configs/data/datasets/sft"
_DATASETS_DIR = _REPO_ROOT / "configs/data/datasets"
_MIXES_DIR = _REPO_ROOT / "configs/data/mixes"

_EXPECTED_CATEGORY_COUNTS = {
    "general_reasoning": 24,
    "math": 21,
    "code_swe": 29,
    "agentic_tool": 13,
    "instruct_chat": 28,
    "domain_safety_multilingual": 23,
}
_EXPECTED_TIER_COUNTS = {
    "clean": 102,
    "filter_rows": 18,
    "gated": 3,
    "teacher_tos": 15,
}
_FORBIDDEN_REPOS = {
    "MegaScience/MegaScience",
    "TIGER-Lab/WebInstructFull",
    "a-m-team/AM-DeepSeek-Distilled-40M",
    "davincimath/davinci-math",
    "HuggingFaceH4/no_robots",
    "databricks/databricks-dolly-15k",
    "teknium/OpenHermes-2.5",
}
_FORBIDDEN_PREFIXES = ("KodCode/KodCode-V1",)


def _load_sft_specs() -> list[tuple[Path, DatasetSpec]]:
    """Load all SFT dataset YAML configs as validated DatasetSpec instances."""
    specs: list[tuple[Path, DatasetSpec]] = []
    for path in sorted(_SFT_DIR.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        specs.append((path, DatasetSpec(**raw)))
    return specs


def test_license_policy_commercial_rules() -> None:
    """LicensePolicy allows commercial SFT licenses with attribution and denies restricted ones."""
    policy = LicensePolicy.from_yaml(_LICENSE_POLICY_PATH)
    for lic in ("openmdw-1.1", "nvidia-open-model", "nvidia-open-data", "mixed-permissive"):
        assert policy.is_allowed([lic]), f"Expected {lic} to be allowed"
        assert policy.requires_attribution([lic]), f"Expected {lic} to require attribution"

    for denied in ("cc-by-nc", "gpl", "agpl", "unknown", "gated"):
        assert not policy.is_allowed([denied]), f"Expected {denied} to be denied"


def test_sft_catalog_inventory_tiers_and_compliance() -> None:
    """All 130 SFT YAMLs satisfy category/tier counts, gating rules, and forbidden-repo bans."""
    policy = LicensePolicy.from_yaml(_LICENSE_POLICY_PATH)
    entries = _load_sft_specs()
    assert len(entries) == 138

    repos = [spec.hf_repo for _, spec in entries]
    assert len(set(repos)) == 138
    assert set(repos).isdisjoint(_FORBIDDEN_REPOS)
    for repo in repos:
        assert repo is not None and not repo.startswith(_FORBIDDEN_PREFIXES), (
            f"Forbidden repo prefix registered: {repo}"
        )

    cat_counts = Counter(spec.sft_category for _, spec in entries)
    tier_counts = Counter(spec.compliance_tier for _, spec in entries)
    assert dict(cat_counts) == _EXPECTED_CATEGORY_COUNTS
    assert dict(tier_counts) == _EXPECTED_TIER_COUNTS

    for path, spec in entries:
        if spec.compliance_tier == "teacher_tos":
            assert spec.enabled is False, f"{path.name} teacher_tos must be disabled"
            with pytest.raises(LicenseViolationError):
                HfTextDataset.from_yaml(path, policy=policy)
        elif spec.compliance_tier == "clean":
            assert spec.enabled is True, f"{path.name} clean must be enabled"
            assert spec.requires_hf_token is False, f"{path.name} clean must not require HF token"
        elif spec.compliance_tier == "gated":
            assert spec.requires_hf_token is True, f"{path.name} gated must require HF token"
            assert spec.enabled is True, f"{path.name} gated must be enabled"
        elif spec.compliance_tier == "filter_rows":
            flt = spec.filters
            has_row_gate = bool(
                spec.license_field
                or flt.get("allowed_sources")
                or flt.get("exclude_sources")
                or flt.get("allowed_record_licenses")
            )
            assert has_row_gate, f"{path.name} filter_rows missing row-level filter"


def test_hf_text_dataset_runtime_behavior() -> None:
    """HfTextDataset enforces mixed-permissive gating, chat formatting, and source filters."""
    policy = LicensePolicy.from_yaml(_LICENSE_POLICY_PATH)

    with pytest.raises(ConfigSchemaError):
        HfTextDataset(
            name="bad_mixed",
            hf_repo="org/mixed-no-field",
            license="mixed-permissive",
            policy=policy,
        )

    plain_ds = HfTextDataset(
        name="plain",
        hf_repo="org/plain",
        license="apache-2.0",
        message_format="text",
        policy=policy,
    )
    plain_item = plain_ds._format_record({"text": "Raw text body"})
    assert plain_item is not None
    assert plain_item["text"] == "Raw text body"

    chat_ds = HfTextDataset(
        name="chat",
        hf_repo="org/chat",
        license="apache-2.0",
        message_format="messages",
        filters={"allowed_sources": ["good_src"], "exclude_sources": ["bad_src"]},
        policy=policy,
    )
    good = chat_ds._format_record(
        {
            "source": "good_src",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        }
    )
    assert good is not None
    assert good["text"] == (
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n"
    )
    assert (
        chat_ds._format_record(
            {"source": "good_src", "messages": [{"role": "user", "content": "Hi"}]}
        )
        is None
    )

    assert (
        chat_ds._format_record(
            {"source": "bad_src", "messages": [{"role": "user", "content": "Hi"}]}
        )
        is None
    )
    assert (
        chat_ds._format_record(
            {"source": "other_src", "messages": [{"role": "user", "content": "Hi"}]}
        )
        is None
    )


@pytest.mark.parametrize(
    "mix_filename",
    ["sft_commercial_clean.yaml", "midtrain_annealing_sft.yaml"],
)
def test_sft_mixes_valid_and_clean(mix_filename: str) -> None:
    """Commercial SFT mixes sum to 1.0, use enabled sets, and exclude teacher_tos/gated."""
    mix_path = _MIXES_DIR / mix_filename
    raw = yaml.safe_load(mix_path.read_text(encoding="utf-8"))
    stable = raw["stages"]["stable"]
    assert abs(sum(float(item["weight"]) for item in stable) - 1.0) <= 1e-6

    policy = LicensePolicy.from_yaml(_LICENSE_POLICY_PATH)
    WeightedDatasetStreamer(
        mix_path=mix_path,
        datasets_dir=_DATASETS_DIR,
        policy=policy,
    )

    for item in stable:
        ds_path = _DATASETS_DIR / f"{item['dataset']}.yaml"
        assert ds_path.is_file(), f"Missing dataset YAML referenced by {mix_filename}: {ds_path}"
        spec = DatasetSpec(**yaml.safe_load(ds_path.read_text(encoding="utf-8")))
        assert spec.enabled is True, f"Disabled dataset in {mix_filename}: {item['dataset']}"
        assert spec.compliance_tier not in {"teacher_tos", "gated"}, (
            f"Disallowed tier '{spec.compliance_tier}' in {mix_filename}: {item['dataset']}"
        )
        HfTextDataset.from_yaml(ds_path, policy=policy)
