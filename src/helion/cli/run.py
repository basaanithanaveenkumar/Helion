"""Unified CLI entry point ``helion-run`` / ``python -m helion.cli.run``."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

from helion.cli.cloud import main as cloud_main
from helion.cli.tokenizer import main as tokenizer_main
from helion.cli.train import main as train_main
from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a Helion YAML config to the appropriate training or study pipeline."""
    parser = argparse.ArgumentParser(prog="helion-run", description="Unified Helion runner.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    args = parser.parse_args(argv)
    yaml_path = Path(args.config)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Config not found: {yaml_path}")
    data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    if not isinstance(data, dict):
        raise ConfigSchemaError(f"Config {yaml_path} must be a YAML mapping.")
    if data.get("type") == "gcp" or "gcs_bucket" in data:
        return cloud_main(["launch", "--config", str(yaml_path)])
    if "vocab_sizes" in data and "tokenizer_type" in data:
        return tokenizer_main(["study", "--config", str(yaml_path)])
    if "model_config" in data or "train_cache_dir" in data:
        cli_args = ["--config", str(yaml_path)]
        if args.resume is not None:
            cli_args.extend(["--resume", args.resume])
        if args.max_steps is not None:
            cli_args.extend(["--max-steps", str(args.max_steps)])
        return train_main(cli_args)
    raise ConfigSchemaError(f"Unable to infer pipeline stage from config keys in {yaml_path}.")


if __name__ == "__main__":
    raise SystemExit(main())
