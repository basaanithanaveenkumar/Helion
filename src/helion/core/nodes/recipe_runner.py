"""Section 9.5 recipe loader supporting ``base:`` inheritance and dotted ``overrides:``."""

import copy
from pathlib import Path
from typing import Any

import yaml

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.sequential_model_expander import SequentialModelExpander

_ALLOWED_RECIPE_KEYS = {
    "pipeline", "logging", "output_root", "seed", "stages", "evaluation",
    "visualization", "training",
}


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for dotted_key, value in overrides.items():
        parts = str(dotted_key).split(".")
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return merged


class RecipeRunner:
    """Loads, merges, resolves, and validates Section 9.5 recipe YAML files."""

    def __init__(self, configs_root: str | Path = "configs") -> None:
        """Bind root directory containing ``layers/``, ``blocks/``, ``models/``, ``recipes/``."""
        self.configs_root = Path(configs_root)

    def load_yaml(self, path: str | Path) -> dict[str, Any]:
        """Load a YAML mapping with duplicate-key rejection."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        try:
            data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigSchemaError(f"Config {yaml_path} must be a YAML mapping.")
        return data

    def load_recipe(
        self, recipe_path: str | Path, _seen: set[Path] | None = None
    ) -> dict[str, Any]:
        """Load a recipe YAML, detect ``base:`` cycles, and apply dotted ``overrides:``."""
        path = Path(recipe_path).resolve()
        seen = set(_seen or ())
        if path in seen:
            raise CycleError(f"Circular recipe 'base:' inheritance involving {path}.")
        seen.add(path)
        raw = self.load_yaml(path)
        if "base" not in raw:
            extra = set(raw) - _ALLOWED_RECIPE_KEYS
            if extra:
                raise ConfigSchemaError(
                    f"Recipe {path}: unknown top-level keys {sorted(extra)}."
                )
            return raw
        extra = set(raw) - {"base", "overrides"}
        if extra:
            raise ConfigSchemaError(
                f"Variant recipe {path} must contain only 'base' and 'overrides', "
                f"got extra keys {sorted(extra)}."
            )
        base_ref = Path(str(raw["base"]))
        base_path = base_ref if base_ref.is_file() else (path.parent / base_ref)
        base_data = self.load_recipe(base_path, _seen=seen)
        overrides = raw.get("overrides") or {}
        if not isinstance(overrides, dict):
            raise ConfigSchemaError(f"Variant recipe {path}: 'overrides' must be a mapping.")
        return _deep_merge(base_data, overrides)

    def validate_recipe(self, recipe: dict[str, Any]) -> None:
        """Run Section 9.6 load/build checks across all stages before stage 1 executes."""
        import helion.nn.blocks  # noqa: F401
        import helion.nn.layers  # noqa: F401
        block_defs = self.load_block_defs()
        validator = GraphValidator(block_defs)
        for stage_name, stage_cfg in recipe.get("stages", {}).items():
            if not isinstance(stage_cfg, dict):
                raise ConfigSchemaError(f"Stage '{stage_name}' must be a mapping.")
            if "model" in stage_cfg:
                model_cfg = self.resolve_section("models", str(stage_cfg["model"]))
                if SequentialModelExpander.is_sequential_model(model_cfg):
                    m_name, exp_spec, merged = SequentialModelExpander().expand(
                        model_cfg, block_defs
                    )
                    GraphValidator(merged).validate(exp_spec, level="model", node_path=m_name)
                elif "nodes" in model_cfg:
                    validator.validate(model_cfg, level="model", node_path=str(stage_cfg["model"]))

    def resolve_section(self, folder: str, name_or_path: str) -> dict[str, Any]:
        """Resolve a named config from ``configs/<folder>/<name>.yaml`` or an explicit path."""
        candidate = Path(name_or_path)
        if candidate.is_file():
            return self.load_yaml(candidate)
        stem = name_or_path if name_or_path.endswith(".yaml") else f"{name_or_path}.yaml"
        return self.load_yaml(self.configs_root / folder / stem)

    def load_block_defs(self) -> dict[str, dict[str, Any]]:
        """Load all Section 9 YAML block specs under ``configs/blocks/``."""
        blocks_dir = self.configs_root / "blocks"
        if not blocks_dir.is_dir():
            return {}
        return {
            path.stem: self.load_yaml(path) for path in sorted(blocks_dir.glob("*.yaml"))
        }

    def stage_output_dir(self, recipe: dict[str, Any], recipe_name: str, stage: str) -> Path:
        """Return ``<output_root>/<recipe_name>/<stage>`` per Section 9.5."""
        root = Path(str(recipe.get("output_root", "outputs/runs")))
        return root / recipe_name / stage

    def save_resolved_recipe(self, recipe: dict[str, Any], stage_dir: str | Path) -> Path:
        """Atomically persist ``resolved_recipe.yaml`` inside ``stage_dir``."""
        out_dir = Path(stage_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "resolved_recipe.yaml"
        tmp = target.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
        tmp.replace(target)
        return target
