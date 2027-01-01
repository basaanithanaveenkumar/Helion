"""Deterministic seeded interleaver enforcing RLVR vs preference stream separation."""

import math
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.license_violation_error import LicenseViolationError
from helion.core.registry import LOADERS
from helion.data.datasets.rl_stream_dataset import RlStreamDataset
from helion.data.licensing.license_policy import LicensePolicy

STREAM_FAMILIES: dict[str, str] = {
    "rlvr": "rlvr",
    "preference": "preference",
    "reward_model": "preference",
    "safety": "preference",
}
_VALID_FAMILIES: frozenset[str] = frozenset({"rlvr", "preference"})


@LOADERS.register("rl_stream_mixer")
class RlStreamMixer:
    """Interleaves RL streams of one family (``rlvr`` or ``preference``) by weight."""

    sources: list[tuple[str, Iterable[dict[str, Any]], float, str]]
    stream_family: Literal["rlvr", "preference"]
    seed: int
    total_records: int | None

    def __init__(
        self,
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]],
        stream_family: Literal["rlvr", "preference"] | None = None,
        seed: int = 42,
        total_records: int | None = None,
        allow_teacher_tos: bool = False,
        allow_gated: bool = False,
    ) -> None:
        """Validate source compliance, weights sum to 1.0, and single-family separation."""
        if not sources:
            raise ConfigSchemaError("RlStreamMixer requires at least one source.")
        if stream_family is not None and stream_family not in _VALID_FAMILIES:
            raise ConfigSchemaError(f"Invalid stream_family: {stream_family!r}.")
        if total_records is not None and total_records < 0:
            raise ValueError(f"total_records must be >= 0, got {total_records}.")
        resolved_family = self._validate_sources(
            sources, stream_family, allow_teacher_tos, allow_gated
        )
        self.sources = list(sources)
        self.stream_family = resolved_family
        self.seed = seed
        self.total_records = total_records

    @staticmethod
    def _validate_source_spec(
        name: str, iterable: Iterable[dict[str, Any]], allow_teacher_tos: bool, allow_gated: bool
    ) -> None:
        """Check ``.spec`` compliance flags when the iterable carries dataset metadata."""
        spec = getattr(iterable, "spec", None)
        if spec is None:
            return
        if not getattr(spec, "enabled", True):
            raise LicenseViolationError(f"Dataset '{name}' is disabled and cannot be mixed.")
        tier = getattr(spec, "compliance_tier", None)
        if tier == "teacher_tos" and not allow_teacher_tos:
            raise LicenseViolationError(
                f"Dataset '{name}' has compliance_tier='teacher_tos' and is excluded by default."
            )
        is_gated = tier == "gated" or getattr(spec, "requires_hf_token", False)
        if is_gated and not allow_gated:
            raise LicenseViolationError(
                f"Dataset '{name}' is gated/token-required and is excluded by default."
            )

    def _validate_sources(
        self,
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]],
        stream_family: Literal["rlvr", "preference"] | None,
        allow_teacher_tos: bool,
        allow_gated: bool,
    ) -> Literal["rlvr", "preference"]:
        """Enforce positive finite weights summing to 1.0 and single stream family."""
        active_family: str | None = stream_family
        total_weight = 0.0
        for name, iterable, weight, rl_stream_type in sources:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ConfigSchemaError(f"Weight for '{name}' must be numeric, got {weight!r}.")
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                raise ConfigSchemaError(f"Weight for '{name}' must be finite and > 0, got {w!r}.")
            family = STREAM_FAMILIES.get(rl_stream_type)
            if family is None:
                raise ConfigSchemaError(f"Unknown rl_stream_type '{rl_stream_type}' for '{name}'.")
            active_family = family if active_family is None else active_family
            if family != active_family:
                raise ConfigSchemaError(
                    f"Cross-stream mixing rejected: '{name}' ({rl_stream_type} -> {family}) "
                    f"cannot mix with '{active_family}' stream."
                )
            self._validate_source_spec(name, iterable, allow_teacher_tos, allow_gated)
            total_weight += w
        if abs(total_weight - 1.0) > 1e-6:
            raise ConfigSchemaError(
                f"Mix weights must sum to 1.0 (+/-1e-6), got {total_weight:.8f}."
            )
        return "rlvr" if active_family == "rlvr" else "preference"

    @classmethod
    def _load_mix_yaml(cls, path: str | Path) -> tuple[str, int, list[dict[str, Any]]]:
        """Parse and validate top-level fields of an RL mix YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Mix YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Mix YAML must be a mapping: {yaml_path}")
        if not isinstance(raw.get("name"), str) or not raw["name"].strip():
            raise ConfigSchemaError(f"Mix YAML missing valid 'name': {yaml_path}")
        stream_type = raw.get("stream_type")
        if stream_type not in _VALID_FAMILIES:
            raise ConfigSchemaError(
                f"Mix YAML 'stream_type' must be 'rlvr' or 'preference', got {stream_type!r}."
            )
        seed = raw.get("seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ConfigSchemaError(f"Mix YAML 'seed' must be an int, got {seed!r}.")
        stages = raw.get("stages")
        if not isinstance(stages, dict) or set(stages) != {"stable"}:
            raise ConfigSchemaError(f"Mix YAML must define 'stages.stable': {yaml_path}")
        entries = stages.get("stable")
        if not isinstance(entries, list) or not entries:
            raise ConfigSchemaError(f"Mix YAML 'stages.stable' must be non-empty: {yaml_path}")
        return stream_type, seed, entries

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        datasets_dir: str | Path = "configs/data/datasets/rl",
        policy: LicensePolicy | None = None,
        total_records: int | None = None,
        allow_teacher_tos: bool = False,
        allow_gated: bool = False,
    ) -> "RlStreamMixer":
        """Load a decoupled RL mix YAML and build validated streaming sources."""
        stream_type, seed, entries = cls._load_mix_yaml(path)
        ds_dir = Path(datasets_dir)
        seen: set[str] = set()
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]] = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("dataset"), str):
                raise ConfigSchemaError(f"Invalid mix source entry: {entry!r}.")
            ds_name = entry["dataset"].strip()
            if not ds_name or ds_name in seen:
                raise ConfigSchemaError(f"Duplicate or empty dataset name '{ds_name}' in mix.")
            if "weight" not in entry:
                raise ConfigSchemaError(f"Mix entry '{ds_name}' missing 'weight'.")
            seen.add(ds_name)
            ds_path = ds_dir / f"{ds_name}.yaml"
            if not ds_path.is_file():
                raise FileNotFoundError(f"Dataset YAML not found: {ds_path}")
            ds = RlStreamDataset.from_yaml(
                ds_path, policy=policy, allow_teacher_tos=allow_teacher_tos
            )
            cls._validate_source_spec(ds_name, ds, allow_teacher_tos, allow_gated)
            stream_kind = ds.spec.rl_stream_type or "rlvr"
            sources.append((ds_name, ds, entry["weight"], stream_kind))
        family: Literal["rlvr", "preference"] = "rlvr" if stream_type == "rlvr" else "preference"
        return cls(
            sources=sources,
            stream_family=family,
            seed=seed,
            total_records=total_records,
            allow_teacher_tos=allow_teacher_tos,
            allow_gated=allow_gated,
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield interleaved records deterministically, removing exhausted iterators."""
        if self.total_records == 0:
            return
        rng = random.Random(self.seed)
        active: list[tuple[Iterator[dict[str, Any]], float]] = [
            (iter(iterable), float(weight)) for _, iterable, weight, _ in self.sources
        ]
        yielded = 0
        while active and (self.total_records is None or yielded < self.total_records):
            weights = [entry[1] for entry in active]
            idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
            iterator, _ = active[idx]
            try:
                yield next(iterator)
            except StopIteration:
                active.pop(idx)
                continue
            yielded += 1
