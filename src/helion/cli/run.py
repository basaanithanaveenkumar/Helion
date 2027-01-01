"""Unified CLI entry point ``helion-run`` / ``python -m helion.cli.run``."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from helion.cli.cloud import main as cloud_main
from helion.cli.colab import main as colab_main
from helion.cli.grpo import main as grpo_main
from helion.cli.tokenizer import main as tokenizer_main
from helion.cli.train import main as train_main
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.logging_utils.exception_handler import ExceptionHandler


def _save_resolved_model(runner: RecipeRunner, stage: dict[str, object], stage_dir: Path) -> None:
    import yaml

    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    if "model" in stage:
        m_cfg = runner.resolve_section("models", str(stage["model"]))
        if SequentialModelExpander.is_sequential_model(m_cfg):
            _, exp_spec, _ = SequentialModelExpander().expand(m_cfg, runner.load_block_defs())
            (stage_dir / "resolved_model.yaml").write_text(
                yaml.safe_dump(exp_spec, sort_keys=False), encoding="utf-8"
            )


def _dispatch_recipe(
    yaml_path: Path, resume: str | None, max_steps: int | None, dry_run: bool = False
) -> int:
    import yaml

    from helion.training.engine.train_config import TrainConfig

    runner = RecipeRunner()
    recipe = runner.load_recipe(yaml_path)
    # Section 9.6: validate all stages before the first stage executes.
    runner.validate_recipe(recipe)
    stage_dir = runner.stage_output_dir(recipe, yaml_path.stem, "pretrain")
    saved = runner.save_resolved_recipe(recipe, stage_dir)
    logger.info(f"Resolved recipe '{yaml_path.stem}' -> {saved}")
    pretrain = recipe.get("stages", {}).get("pretrain", {})
    _save_resolved_model(runner, pretrain, stage_dir)
    if dry_run:
        logger.info(f"Dry-run validation succeeded for recipe '{yaml_path.stem}'.")
        return 0
    train_yaml = runner.configs_root / "training" / f"{pretrain.get('training', 'pretrain')}.yaml"
    overrides: dict[str, object] = {"output_dir": str(stage_dir)}
    if "seed" in recipe:
        overrides["seed"] = int(recipe["seed"])
    if "model" in pretrain:
        model_path = runner.configs_root / "models" / f"{pretrain['model']}.yaml"
        overrides["model_config"] = str(model_path)
    if resume is not None:
        overrides["resume_from"] = resume
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    cfg = TrainConfig.from_yaml(train_yaml).model_copy(update=overrides)
    effective_yaml = stage_dir / "effective_train_config.yaml"
    effective_yaml.write_text(
        yaml.safe_dump(cfg.model_dump(by_alias=True), sort_keys=False), encoding="utf-8"
    )
    return train_main(["--config", str(effective_yaml)])


def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="helion-run", description="Unified Helion runner.")
    parser.add_argument("--config", required=True, help="Path to recipe or stage YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--dry-run", action="store_true", help="Validate recipe without training.")
    args = parser.parse_args(argv)
    yaml_path = Path(args.config)
    data = RecipeRunner().load_yaml(yaml_path)
    if data.get("type") == "colab" or "drive_output_dir" in data:
        return colab_main(["launch", "--config", str(yaml_path)])
    if data.get("type") == "gcp" or "gcs_bucket" in data:
        return cloud_main(["launch", "--config", str(yaml_path)])
    if "base" in data or "stages" in data:
        return _dispatch_recipe(yaml_path, args.resume, args.max_steps, args.dry_run)
    if "vocab_sizes" in data and "tokenizer_type" in data:
        return tokenizer_main(["study", "--config", str(yaml_path)])
    if "group_size" in data and "loop_split_weights" in data:
        cli_args = ["--config", str(yaml_path)]
        if args.resume is not None:
            cli_args.extend(["--resume", args.resume])
        if args.max_steps is not None:
            cli_args.extend(["--max-steps", str(args.max_steps)])
        return grpo_main(cli_args)
    if "model_config" in data or "train_cache_dir" in data:
        cli_args = ["--config", str(yaml_path)]
        if args.resume is not None:
            cli_args.extend(["--resume", args.resume])
        if args.max_steps is not None:
            cli_args.extend(["--max-steps", str(args.max_steps)])
        return train_main(cli_args)
    raise ConfigSchemaError(f"Unable to infer pipeline stage from config keys in {yaml_path}.")


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a Helion recipe/config with single-site loguru error handling."""
    return ExceptionHandler.run(lambda: _run_cli(argv), context="helion-run")


if __name__ == "__main__":
    raise SystemExit(main())
