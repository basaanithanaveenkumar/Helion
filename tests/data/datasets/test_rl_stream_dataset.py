"""Blind unit tests for RlStreamDataset and DatasetSpec RL fields (Section 10)."""

import sys
import types
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml

from helion.core.errors import ConfigSchemaError, LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets import DatasetSpec, RlStreamDataset
from helion.data.licensing.license_policy import LicensePolicy

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs" / "data"
POLICY_YAML = CONFIGS_DIR / "license_policy.yaml"
PRETRAIN_DATASETS_DIR = CONFIGS_DIR / "datasets"


def _policy() -> LicensePolicy:
    """Load Helion's commercial permissive license policy for offline tests."""
    return LicensePolicy.from_yaml(POLICY_YAML)


def _install_mock_load_dataset(
    monkeypatch: pytest.MonkeyPatch,
    records: list[dict[str, Any]],
) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Install an offline fake ``datasets.load_dataset`` that records all invocations."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fake_load_dataset(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, dict(kwargs)))
        return iter(records)

    fake_mod = types.ModuleType("datasets")
    fake_mod.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)
    return calls


def test_hf_rl_registered_in_datasets_registry() -> None:
    """Spec & stub §3: RlStreamDataset is registered in DATASETS under 'hf_rl'."""
    assert "hf_rl" in DATASETS
    assert DATASETS.get("hf_rl") is RlStreamDataset

    ds = DATASETS.build(
        {
            "type": "hf_rl",
            "name": "smoke_rlvr",
            "hf_repo": "org/smoke-rlvr",
            "license": "apache-2.0",
            "rl_stream_type": "rlvr",
            "policy": _policy(),
        }
    )
    assert isinstance(ds, RlStreamDataset)


def test_dataset_spec_backward_compatible_defaults_and_new_rl_fields() -> None:
    """Spec & stub §1: DatasetSpec preserves all pretrain defaults and adds optional RL fields."""
    legacy = DatasetSpec(name="legacy_web", license="odc-by")
    assert legacy.type == "hf_text"
    assert legacy.split == "train"
    assert legacy.text_field == "text"
    assert legacy.domain == "english"
    assert legacy.requires_hf_token is False
    assert legacy.requires_attribution is False
    assert legacy.enabled is True
    assert legacy.filters == {}
    assert legacy.hf_repo is None
    assert legacy.subset is None
    assert legacy.data_dir is None
    assert legacy.builder is None
    assert legacy.data_files is None
    assert legacy.license_field is None
    assert legacy.path is None

    # New SFT/RL fields use backward-compatible defaults for existing YAMLs.
    assert legacy.compliance_tier == "clean"
    assert legacy.rl_category is None
    assert legacy.rl_stream_type is None
    assert legacy.prompt_field is None
    assert legacy.target_field is None
    assert legacy.chosen_field is None
    assert legacy.rejected_field is None
    assert legacy.solve_rate_field is None

    # StrictModel still rejects invalid enum values and unknown fields.
    with pytest.raises(pydantic.ValidationError):
        DatasetSpec(name="bad_tier", license="mit", compliance_tier="noncommercial")  # type: ignore[arg-type]
    with pytest.raises(pydantic.ValidationError):
        DatasetSpec(name="bad_stream", license="mit", rl_stream_type="sft")  # type: ignore[arg-type]
    with pytest.raises(pydantic.ValidationError):
        DatasetSpec(name="bad_extra", license="mit", unknown_rl_flag=True)  # type: ignore[call-arg]

    # Existing pretrain/SFT YAMLs parse cleanly with unchanged defaults.
    for yaml_path in sorted(PRETRAIN_DATASETS_DIR.glob("*.yaml")):
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        spec = DatasetSpec(**raw)
        assert spec.compliance_tier == "clean"
        assert spec.rl_category is None


@pytest.mark.parametrize(
    "bad_license",
    ["", "unknown", "gated", "gpl-3.0", "agpl-3.0", "cc-by-nc-4.0", "cc-by-sa-4.0"],
)
def test_rl_stream_dataset_rejects_disallowed_licenses(bad_license: str) -> None:
    """Spec & stub §3: disallowed licenses raise LicenseViolationError at init."""
    with pytest.raises(LicenseViolationError):
        RlStreamDataset(
            name="blocked_rl",
            hf_repo="org/blocked",
            license=bad_license,
            policy=_policy(),
        )


def test_rl_stream_dataset_rejects_disabled_and_teacher_tos_by_default() -> None:
    """Spec & stub §3: enabled=False and unapproved teacher_tos raise LicenseViolationError."""
    policy = _policy()
    with pytest.raises(LicenseViolationError):
        RlStreamDataset(
            name="disabled_rl",
            hf_repo="org/disabled",
            license="mit",
            enabled=False,
            policy=policy,
        )

    with pytest.raises(LicenseViolationError):
        RlStreamDataset(
            name="tos_rl",
            hf_repo="org/tos",
            license="mit",
            compliance_tier="teacher_tos",
            enabled=True,
            policy=policy,
        )

    # Disabled teacher_tos remains blocked even if allow_teacher_tos=True.
    with pytest.raises(LicenseViolationError):
        RlStreamDataset(
            name="tos_disabled",
            hf_repo="org/tos",
            license="mit",
            compliance_tier="teacher_tos",
            enabled=False,
            allow_teacher_tos=True,
            policy=policy,
        )

    opted_in = RlStreamDataset(
        name="tos_opt_in",
        hf_repo="org/tos",
        license="mit",
        compliance_tier="teacher_tos",
        enabled=True,
        allow_teacher_tos=True,
        policy=policy,
    )
    assert opted_in.spec.compliance_tier == "teacher_tos"


def test_filter_rows_requires_explicit_row_filter_config() -> None:
    """Spec & stub §3: compliance_tier='filter_rows' without row filter raises ConfigSchemaError."""
    policy = _policy()
    with pytest.raises(ConfigSchemaError):
        RlStreamDataset(
            name="missing_filter",
            hf_repo="org/mixed",
            license="mit",
            compliance_tier="filter_rows",
            policy=policy,
        )

    # Difficulty band alone is not a row-provenance filter.
    with pytest.raises(ConfigSchemaError):
        RlStreamDataset(
            name="only_difficulty",
            hf_repo="org/mixed",
            license="mit",
            compliance_tier="filter_rows",
            solve_rate_field="sr",
            filters={"min_solve_rate": 0.05, "max_solve_rate": 0.85},
            policy=policy,
        )

    by_license = RlStreamDataset(
        name="with_license_field",
        hf_repo="org/mixed",
        license="cc-by-4.0",
        compliance_tier="filter_rows",
        license_field="license_name",
        policy=policy,
    )
    assert by_license.spec.license_field == "license_name"

    by_models = RlStreamDataset(
        name="with_model_filter",
        hf_repo="org/mixed",
        license="odc-by",
        compliance_tier="filter_rows",
        filters={"model_fields": ["chosen_model"], "exclude_models": ["gpt-4"]},
        policy=policy,
    )
    assert by_models.spec.compliance_tier == "filter_rows"


def test_negative_skip_rows_or_max_records_raise_value_error() -> None:
    """Spec & stub §3: negative skip_rows or max_records raise ValueError."""
    policy = _policy()
    with pytest.raises(ValueError):
        RlStreamDataset(
            name="neg_skip", hf_repo="org/a", license="mit", skip_rows=-1, policy=policy
        )
    with pytest.raises(ValueError):
        RlStreamDataset(
            name="neg_max", hf_repo="org/a", license="mit", max_records=-1, policy=policy
        )


def test_streaming_and_token_forwarding_non_gated_vs_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec & stub §3: load_dataset called with streaming=True and token=True iff gated."""
    fake_rows = [{"prompt": "1+1?", "ground_truth": "2"}]
    calls = _install_mock_load_dataset(monkeypatch, fake_rows)
    policy = _policy()

    clean_ds = RlStreamDataset(
        name="clean_math",
        hf_repo="org/clean-math",
        license="mit",
        domain="math",
        subset="main",
        split="train",
        requires_hf_token=False,
        policy=policy,
    )
    out_clean = list(clean_ds)
    assert out_clean == [
        {
            "domain": "math",
            "messages": [{"role": "user", "content": "1+1?"}],
            "prompt": "<|im_start|>user\n1+1?<|im_end|>\n<|im_start|>assistant\n",
            "verifier_target": "2",
        }
    ]
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("org/clean-math",)
    assert kwargs["streaming"] is True
    assert kwargs["name"] == "main"
    assert kwargs["split"] == "train"
    assert "token" not in kwargs

    calls_gated = _install_mock_load_dataset(monkeypatch, fake_rows)
    gated_ds = RlStreamDataset(
        name="big_math_verified",
        hf_repo="SynthLabsAI/Big-Math-RL-Verified",
        license="apache-2.0",
        domain="math",
        compliance_tier="gated",
        requires_hf_token=True,
        policy=policy,
    )
    assert len(list(gated_ds)) == 1
    _, gated_kwargs = calls_gated[0]
    assert gated_kwargs["streaming"] is True
    assert gated_kwargs["token"] is True


def test_iteration_applies_row_and_difficulty_filters_skip_and_max_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec & stub §3: iteration filters rows/difficulty, respects skip_rows and max_records."""
    raw_rows = [
        {
            "prompt": "skip0",
            "ground_truth": "0",
            "license_name": "mit",
            "llama8b_solve_rate": 0.5,
        },
        {
            "prompt": "bad_lic",
            "ground_truth": "1",
            "license_name": "gpl-3.0",
            "llama8b_solve_rate": 0.5,
        },
        {
            "prompt": "too_hard",
            "ground_truth": "2",
            "license_name": "mit",
            "llama8b_solve_rate": 0.01,
        },
        {
            "prompt": "too_easy",
            "ground_truth": "3",
            "license_name": "mit",
            "llama8b_solve_rate": 0.95,
        },
        {
            "prompt": "bool_sr",
            "ground_truth": "4",
            "license_name": "mit",
            "llama8b_solve_rate": True,
        },
        {
            "prompt": "good_1",
            "ground_truth": "5",
            "license_name": "Apache-2.0",
            "llama8b_solve_rate": 0.05,
        },
        {
            "prompt": "good_2",
            "ground_truth": "6",
            "license_name": "MIT",
            "llama8b_solve_rate": 0.85,
        },
        {
            "prompt": "good_3",
            "ground_truth": "7",
            "license_name": "MIT",
            "llama8b_solve_rate": 0.40,
        },
    ]
    _install_mock_load_dataset(monkeypatch, raw_rows)

    ds = RlStreamDataset(
        name="filtered_math",
        hf_repo="org/filtered-math",
        license="apache-2.0",
        domain="math",
        compliance_tier="filter_rows",
        rl_stream_type="rlvr",
        license_field="license_name",
        solve_rate_field="llama8b_solve_rate",
        filters={
            "allowed_record_licenses": ["mit", "apache-2.0"],
            "min_solve_rate": 0.05,
            "max_solve_rate": 0.85,
        },
        policy=_policy(),
        skip_rows=1,
        max_records=2,
    )
    items = list(ds)
    assert items == [
        {
            "domain": "math",
            "messages": [{"role": "user", "content": "good_1"}],
            "prompt": "<|im_start|>user\ngood_1<|im_end|>\n<|im_start|>assistant\n",
            "verifier_target": "5",
        },
        {
            "domain": "math",
            "messages": [{"role": "user", "content": "good_2"}],
            "prompt": "<|im_start|>user\ngood_2<|im_end|>\n<|im_start|>assistant\n",
            "verifier_target": "6",
        },
    ]
    assert ds.rows_consumed == 7


def test_from_yaml_forwards_subset_data_files_split_and_validates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec & stub §3: from_yaml forwards subset/data_files/split and raises specific errors."""
    policy = _policy()
    valid_yaml = tmp_path / "hotpotqa.yaml"
    valid_yaml.write_text(
        yaml.safe_dump(
            {
                "type": "hf_rl",
                "name": "hotpotqa",
                "hf_repo": "BytedTsinghua-SIA/hotpotqa",
                "subset": "default",
                "data_files": "hotpotqa_train.parquet",
                "split": "train",
                "domain": "agentic",
                "license": "apache-2.0",
                "compliance_tier": "clean",
                "rl_category": "agentic_tool_rlvr",
                "rl_stream_type": "rlvr",
                "requires_hf_token": False,
                "enabled": True,
                "filters": {},
            }
        ),
        encoding="utf-8",
    )
    calls = _install_mock_load_dataset(
        monkeypatch, [{"question": "Who wrote Hamlet?", "answer": "Shakespeare"}]
    )
    ds = RlStreamDataset.from_yaml(valid_yaml, policy=policy)
    rows = list(ds)
    assert rows == [
        {
            "domain": "agentic",
            "messages": [{"role": "user", "content": "Who wrote Hamlet?"}],
            "prompt": "<|im_start|>user\nWho wrote Hamlet?<|im_end|>\n<|im_start|>assistant\n",
            "verifier_target": "Shakespeare",
        }
    ]
    _, kwargs = calls[0]
    assert kwargs["streaming"] is True
    assert kwargs["name"] == "default"
    assert kwargs["data_files"] == "hotpotqa_train.parquet"
    assert kwargs["split"] == "train"
    assert "token" not in kwargs

    with pytest.raises(FileNotFoundError):
        RlStreamDataset.from_yaml(tmp_path / "does_not_exist.yaml", policy=policy)

    not_dict = tmp_path / "list.yaml"
    not_dict.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        RlStreamDataset.from_yaml(not_dict, policy=policy)

    missing_repo = tmp_path / "no_repo.yaml"
    missing_repo.write_text("type: hf_rl\nname: x\nlicense: mit\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        RlStreamDataset.from_yaml(missing_repo, policy=policy)

    disabled_yaml = tmp_path / "disabled.yaml"
    disabled_yaml.write_text(
        "type: hf_rl\nname: x\nhf_repo: org/x\nlicense: mit\n"
        "compliance_tier: teacher_tos\nenabled: false\n",
        encoding="utf-8",
    )
    with pytest.raises(LicenseViolationError):
        RlStreamDataset.from_yaml(disabled_yaml, policy=policy)
