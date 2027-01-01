"""Blind unit tests for RlStreamMixer (Section 10, spec + stubs #7 & #9 only)."""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from helion.core.errors import ConfigSchemaError, LicenseViolationError
from helion.core.registry import LOADERS
from helion.data.datasets import DatasetSpec
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.mixing import RlStreamMixer

POLICY_YAML = Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"


class _MockSpecStream:
    """Small in-memory iterable attaching a DatasetSpec to test compliance checks offline."""

    def __init__(self, spec: DatasetSpec, records: list[dict[str, Any]]) -> None:
        self.spec = spec
        self._records = list(records)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._records)


def _rlvr_records(source: str, count: int) -> list[dict[str, Any]]:
    """Build deterministic CPU-only fake RLVR records."""
    return [
        {"domain": source, "prompt": f"{source}_q_{idx}", "verifier_target": str(idx)}
        for idx in range(count)
    ]


def _pref_records(source: str, count: int) -> list[dict[str, Any]]:
    """Build deterministic CPU-only fake preference records."""
    return [
        {
            "domain": source,
            "prompt": f"{source}_p_{idx}",
            "chosen": f"good_{idx}",
            "rejected": f"bad_{idx}",
        }
        for idx in range(count)
    ]


def _write_rl_dataset_yaml(
    datasets_dir: Path,
    name: str,
    *,
    rl_stream_type: str = "rlvr",
    compliance_tier: str = "clean",
    enabled: bool = True,
    requires_hf_token: bool = False,
    license_name: str = "apache-2.0",
) -> Path:
    """Write a minimal valid RL dataset YAML into ``datasets_dir``."""
    payload: dict[str, Any] = {
        "type": "hf_rl",
        "name": name,
        "hf_repo": f"org/{name}",
        "domain": name,
        "license": license_name,
        "compliance_tier": compliance_tier,
        "rl_stream_type": rl_stream_type,
        "requires_hf_token": requires_hf_token,
        "enabled": enabled,
        "filters": {},
    }
    path = datasets_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_rl_stream_mixer_registered_and_stream_families() -> None:
    """Spec & stub §4: RlStreamMixer registered under LOADERS['rl_stream_mixer']."""
    from helion.data.mixing.rl_stream_mixer import STREAM_FAMILIES

    assert "rl_stream_mixer" in LOADERS
    assert LOADERS.get("rl_stream_mixer") is RlStreamMixer
    assert STREAM_FAMILIES == {
        "rlvr": "rlvr",
        "preference": "preference",
        "reward_model": "preference",
        "safety": "preference",
    }

    built = LOADERS.build(
        {
            "type": "rl_stream_mixer",
            "sources": [("math", _rlvr_records("math", 3), 1.0, "rlvr")],
            "seed": 42,
        }
    )
    assert isinstance(built, RlStreamMixer)
    assert built.stream_family == "rlvr"


@pytest.mark.parametrize(
    ("sources", "stream_family"),
    [
        (
            [
                ("math", _rlvr_records("math", 2), 0.5, "rlvr"),
                ("dpo", _pref_records("dpo", 2), 0.5, "preference"),
            ],
            None,
        ),
        (
            [
                ("math", _rlvr_records("math", 2), 0.5, "rlvr"),
                ("rm", _pref_records("rm", 2), 0.5, "reward_model"),
            ],
            None,
        ),
        (
            [
                ("math", _rlvr_records("math", 2), 0.5, "rlvr"),
                ("safe", _pref_records("safe", 2), 0.5, "safety"),
            ],
            None,
        ),
        ([("dpo", _pref_records("dpo", 2), 1.0, "preference")], "rlvr"),
        ([("math", _rlvr_records("math", 2), 1.0, "rlvr")], "preference"),
        ([("bad", _rlvr_records("bad", 2), 1.0, "unknown_stream")], None),
        ([("math", _rlvr_records("math", 2), 1.0, "rlvr")], "invalid_family"),
    ],
)
def test_cross_stream_and_invalid_stream_family_raise_config_schema_error(
    sources: list[tuple[str, Any, float, str]],
    stream_family: Any,
) -> None:
    """Spec & stub §4: cross-stream mixing (RLVR vs preference/RM/safety) raises error."""
    with pytest.raises(ConfigSchemaError):
        RlStreamMixer(sources=sources, stream_family=stream_family)


def test_offline_preference_family_allows_preference_rm_and_safety_together() -> None:
    """Spec & stub §4: preference, reward_model, and safety share the offline preference family."""
    mixer = RlStreamMixer(
        sources=[
            ("dpo", _pref_records("dpo", 5), 0.5, "preference"),
            ("rm", _pref_records("rm", 5), 0.3, "reward_model"),
            ("safe", _pref_records("safe", 5), 0.2, "safety"),
        ],
        seed=42,
    )
    assert mixer.stream_family == "preference"
    assert len(list(mixer)) == 15


def test_rejects_disabled_teacher_tos_and_gated_sources_by_default() -> None:
    """Spec & stub §4: disabled, teacher_tos, and gated sources raise LicenseViolationError."""
    disabled_stream = _MockSpecStream(
        DatasetSpec(name="dis", hf_repo="org/dis", license="mit", enabled=False),
        _rlvr_records("dis", 2),
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer(sources=[("dis", disabled_stream, 1.0, "rlvr")])

    tos_stream = _MockSpecStream(
        DatasetSpec(
            name="tos",
            hf_repo="org/tos",
            license="mit",
            compliance_tier="teacher_tos",
            enabled=True,
        ),
        _pref_records("tos", 2),
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer(sources=[("tos", tos_stream, 1.0, "preference")])
    allowed_tos = RlStreamMixer(
        sources=[("tos", tos_stream, 1.0, "preference")], allow_teacher_tos=True
    )
    assert len(list(allowed_tos)) == 2

    gated_stream = _MockSpecStream(
        DatasetSpec(
            name="gated",
            hf_repo="org/gated",
            license="apache-2.0",
            compliance_tier="gated",
            requires_hf_token=True,
        ),
        _rlvr_records("gated", 2),
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer(sources=[("gated", gated_stream, 1.0, "rlvr")])
    allowed_gated = RlStreamMixer(
        sources=[("gated", gated_stream, 1.0, "rlvr")], allow_gated=True
    )
    assert len(list(allowed_gated)) == 2

    token_only_stream = _MockSpecStream(
        DatasetSpec(
            name="tok",
            hf_repo="org/tok",
            license="mit",
            compliance_tier="clean",
            requires_hf_token=True,
        ),
        _rlvr_records("tok", 2),
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer(sources=[("tok", token_only_stream, 1.0, "rlvr")])


@pytest.mark.parametrize(
    "weights",
    [
        [],
        [0.5, 0.4],
        [0.6, 0.4001],
        [0.7, 0.5],
        [1.0, 0.0],
        [1.2, -0.2],
        [math.nan, 1.0],
        [math.inf, 0.0],
    ],
)
def test_invalid_weights_raise_config_schema_error(weights: list[float]) -> None:
    """Spec & stub §4: empty sources, non-positive/non-finite weights, or sum != 1.0 raise error."""
    sources = [(f"s{idx}", _rlvr_records(f"s{idx}", 2), w, "rlvr") for idx, w in enumerate(weights)]
    with pytest.raises(ConfigSchemaError):
        RlStreamMixer(sources=sources)


def test_negative_and_zero_total_records() -> None:
    """Spec & stub §4: total_records < 0 raises ValueError; total_records == 0 yields empty."""
    src = [("math", _rlvr_records("math", 5), 1.0, "rlvr")]
    with pytest.raises(ValueError):
        RlStreamMixer(sources=src, total_records=-1)
    assert list(RlStreamMixer(sources=src, total_records=0)) == []


def test_deterministic_seeded_interleaving_and_empirical_weights() -> None:
    """Spec & stub §4: fixed seed reproduces exact interleaving matching configured weights."""
    math_docs = _rlvr_records("math", 600)
    code_docs = _rlvr_records("code", 600)
    sources = [("math", math_docs, 0.75, "rlvr"), ("code", code_docs, 0.25, "rlvr")]

    out_a = list(RlStreamMixer(sources=sources, seed=42, total_records=400))
    out_b = list(RlStreamMixer(sources=sources, seed=42, total_records=400))
    out_c = list(RlStreamMixer(sources=sources, seed=7, total_records=400))

    assert len(out_a) == 400
    assert out_a == out_b
    assert [r["prompt"] for r in out_a] != [r["prompt"] for r in out_c]

    math_ratio = sum(1 for r in out_a if r["domain"] == "math") / 400.0
    # Binomial std over 400 draws is ~0.0216; +/-0.07 prevents flakes on seed=42.
    assert abs(math_ratio - 0.75) <= 0.07


def test_clean_exhaustion_without_restarting_iterators() -> None:
    """Spec & stub §4: exhausted iterators are removed without restart; stops when pool empties."""
    stream_a = _rlvr_records("a", 3)
    stream_b = _rlvr_records("b", 5)

    out = list(
        RlStreamMixer(
            sources=[("a", stream_a, 0.5, "rlvr"), ("b", stream_b, 0.5, "rlvr")],
            seed=42,
            total_records=100,
        )
    )
    assert len(out) == 8
    assert [r["prompt"] for r in out if r["domain"] == "a"] == ["a_q_0", "a_q_1", "a_q_2"]
    assert [r["prompt"] for r in out if r["domain"] == "b"] == [
        "b_q_0",
        "b_q_1",
        "b_q_2",
        "b_q_3",
        "b_q_4",
    ]

    # One empty source + one finite source finishes cleanly with all finite items.
    partial = list(
        RlStreamMixer(
            sources=[("empty", [], 0.5, "rlvr"), ("live", _rlvr_records("live", 4), 0.5, "rlvr")],
            seed=11,
        )
    )
    assert [r["prompt"] for r in partial] == ["live_q_0", "live_q_1", "live_q_2", "live_q_3"]

    # All empty sources terminate immediately.
    assert list(RlStreamMixer(sources=[("e1", [], 0.5, "rlvr"), ("e2", [], 0.5, "rlvr")])) == []


def test_from_yaml_loads_valid_mixes_and_enforces_schema_and_compliance(tmp_path: Path) -> None:
    """Spec & stub §4 + #9: from_yaml validates stages.stable, single-stream, and compliance."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    ds_dir = tmp_path / "rl_datasets"
    ds_dir.mkdir()

    _write_rl_dataset_yaml(ds_dir, "math_a", rl_stream_type="rlvr", compliance_tier="clean")
    _write_rl_dataset_yaml(ds_dir, "code_b", rl_stream_type="rlvr", compliance_tier="clean")
    _write_rl_dataset_yaml(ds_dir, "dpo_a", rl_stream_type="preference", compliance_tier="clean")
    _write_rl_dataset_yaml(ds_dir, "rm_b", rl_stream_type="reward_model", compliance_tier="clean")
    _write_rl_dataset_yaml(ds_dir, "safe_c", rl_stream_type="safety", compliance_tier="clean")
    _write_rl_dataset_yaml(
        ds_dir, "gated_math", rl_stream_type="rlvr", compliance_tier="gated", requires_hf_token=True
    )
    _write_rl_dataset_yaml(
        ds_dir, "tos_dpo", rl_stream_type="preference", compliance_tier="teacher_tos", enabled=False
    )

    valid_rlvr = tmp_path / "rlvr_mix.yaml"
    valid_rlvr.write_text(
        yaml.safe_dump(
            {
                "name": "rlvr_test",
                "stream_type": "rlvr",
                "seed": 123,
                "stages": {
                    "stable": [
                        {"dataset": "math_a", "weight": 0.6},
                        {"dataset": "code_b", "weight": 0.4},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    rlvr_mixer = RlStreamMixer.from_yaml(valid_rlvr, datasets_dir=ds_dir, policy=policy)
    assert rlvr_mixer.stream_family == "rlvr"
    assert rlvr_mixer.seed == 123
    assert len(rlvr_mixer.sources) == 2

    valid_pref = tmp_path / "pref_mix.yaml"
    valid_pref.write_text(
        yaml.safe_dump(
            {
                "name": "pref_test",
                "stream_type": "preference",
                "stages": {
                    "stable": [
                        {"dataset": "dpo_a", "weight": 0.5},
                        {"dataset": "rm_b", "weight": 0.3},
                        {"dataset": "safe_c", "weight": 0.2},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    pref_mixer = RlStreamMixer.from_yaml(valid_pref, datasets_dir=ds_dir, policy=policy)
    assert pref_mixer.stream_family == "preference"
    assert pref_mixer.seed == 42

    # Cross-stream mix YAML raises ConfigSchemaError.
    cross_mix = tmp_path / "cross_mix.yaml"
    cross_mix.write_text(
        yaml.safe_dump(
            {
                "name": "bad_cross",
                "stream_type": "rlvr",
                "stages": {
                    "stable": [
                        {"dataset": "math_a", "weight": 0.5},
                        {"dataset": "dpo_a", "weight": 0.5},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        RlStreamMixer.from_yaml(cross_mix, datasets_dir=ds_dir, policy=policy)

    # Gated and teacher_tos datasets in mix raise LicenseViolationError by default.
    gated_mix = tmp_path / "gated_mix.yaml"
    gated_mix.write_text(
        yaml.safe_dump(
            {
                "name": "gated_test",
                "stream_type": "rlvr",
                "stages": {"stable": [{"dataset": "gated_math", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer.from_yaml(gated_mix, datasets_dir=ds_dir, policy=policy)
    allowed_gated = RlStreamMixer.from_yaml(
        gated_mix, datasets_dir=ds_dir, policy=policy, allow_gated=True
    )
    assert allowed_gated.stream_family == "rlvr"

    tos_mix = tmp_path / "tos_mix.yaml"
    tos_mix.write_text(
        yaml.safe_dump(
            {
                "name": "tos_test",
                "stream_type": "preference",
                "stages": {"stable": [{"dataset": "tos_dpo", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LicenseViolationError):
        RlStreamMixer.from_yaml(tos_mix, datasets_dir=ds_dir, policy=policy)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"name": "no_stages", "stream_type": "rlvr"},
        {"name": "bad_stages_type", "stream_type": "rlvr", "stages": []},
        {
            "name": "wrong_stage_key",
            "stream_type": "rlvr",
            "stages": {"train": [{"dataset": "math_a", "weight": 1.0}]},
        },
        {
            "name": "extra_stage_key",
            "stream_type": "rlvr",
            "stages": {
                "stable": [{"dataset": "math_a", "weight": 1.0}],
                "anneal": [{"dataset": "math_a", "weight": 1.0}],
            },
        },
        {"name": "empty_stable", "stream_type": "rlvr", "stages": {"stable": []}},
        {
            "name": "duplicate_ds",
            "stream_type": "rlvr",
            "stages": {
                "stable": [
                    {"dataset": "math_a", "weight": 0.5},
                    {"dataset": "math_a", "weight": 0.5},
                ]
            },
        },
        {
            "name": "bad_sum",
            "stream_type": "rlvr",
            "stages": {"stable": [{"dataset": "math_a", "weight": 0.7}]},
        },
    ],
)
def test_from_yaml_rejects_malformed_mix_schemas_and_missing_files(
    tmp_path: Path,
    bad_payload: dict[str, Any],
) -> None:
    """Spec & stub §4 + #9: bad mix YAML raises ConfigSchemaError; missing raises FileNotFound."""
    policy = LicensePolicy.from_yaml(POLICY_YAML)
    ds_dir = tmp_path / "rl_datasets"
    ds_dir.mkdir()
    _write_rl_dataset_yaml(ds_dir, "math_a", rl_stream_type="rlvr")

    bad_yaml = tmp_path / "bad_mix.yaml"
    bad_yaml.write_text(yaml.safe_dump(bad_payload), encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        RlStreamMixer.from_yaml(bad_yaml, datasets_dir=ds_dir, policy=policy)

    with pytest.raises(FileNotFoundError):
        RlStreamMixer.from_yaml(tmp_path / "missing_mix.yaml", datasets_dir=ds_dir, policy=policy)

    missing_ds_mix = tmp_path / "missing_ds.yaml"
    missing_ds_mix.write_text(
        yaml.safe_dump(
            {
                "name": "missing_ds",
                "stream_type": "rlvr",
                "stages": {"stable": [{"dataset": "nonexistent_ds", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        RlStreamMixer.from_yaml(missing_ds_mix, datasets_dir=ds_dir, policy=policy)
