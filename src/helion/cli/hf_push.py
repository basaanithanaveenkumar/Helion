"""CLI entry point ``helion-hf-push`` to manually upload a run directory to Hugging Face."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from helion.logging_utils.exception_handler import ExceptionHandler
from helion.training.engine.hf_run_syncer import HfRunSyncer
from helion.training.engine.hf_sync_config import HfSyncConfig


def _build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for ``helion-hf-push``."""
    defaults = HfSyncConfig()
    parser = argparse.ArgumentParser(
        prog="helion-hf-push",
        description="Manually upload a Helion experiment run directory to Hugging Face.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Path to the experiment run folder to upload (e.g. outputs/runs/helion_700m_...).",
    )
    parser.add_argument(
        "--repo-id",
        default=defaults.repo_id,
        help=f"Target Hugging Face model repo ID (default: {defaults.repo_id}).",
    )
    parser.add_argument(
        "--path-in-repo",
        default=None,
        help="Subfolder inside the HF repo (default: basename of --output-dir).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create the repo as public instead of private.",
    )
    parser.add_argument(
        "--allow",
        nargs="+",
        default=None,
        help=(
            "Optional glob patterns to include "
            f"(default: {' '.join(defaults.allow_patterns)})."
        ),
    )
    return parser


def _run_hf_push_cli(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and perform one synchronous upload via ``HfRunSyncer``."""
    args = _build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")
    cfg = HfSyncConfig(
        enabled=True,
        repo_id=args.repo_id,
        private=not args.public,
        path_in_repo=args.path_in_repo,
        allow_patterns=args.allow if args.allow is not None else HfSyncConfig().allow_patterns,
    )
    syncer = HfRunSyncer(output_dir, cfg)
    ok = syncer.push_once()
    if not ok:
        logger.error("Manual Hugging Face push failed for '{}'.", output_dir)
        return 1
    logger.info(
        "Manual Hugging Face push complete: '{}' -> '{}' ({}).",
        output_dir,
        cfg.repo_id,
        syncer.path_in_repo,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``helion-hf-push`` under the shared ``ExceptionHandler``."""
    return ExceptionHandler.run(lambda: _run_hf_push_cli(argv), context="helion-hf-push")


if __name__ == "__main__":
    raise SystemExit(main())
