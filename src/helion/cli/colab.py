"""CLI entry point ``helion-colab`` wrapping ``googlecolab/google-colab-cli``."""

import argparse
import shlex
import sys
from collections.abc import Sequence

from helion.cloud.colab.colab_config import ColabConfig
from helion.cloud.colab.colab_launcher import ColabLauncher
from helion.logging_utils.exception_handler import ExceptionHandler


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helion-colab", description="Helion Colab CLI launcher.")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("launch", "status", "download", "stop"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to ColabConfig YAML file.")
        p.add_argument("--dry-run", action="store_true", help="Print colab commands without run.")
    return parser


def _run_cli(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = ColabConfig.from_yaml(args.config)
    launcher = ColabLauncher(config=config, dry_run=bool(args.dry_run))
    result = getattr(launcher, args.command)()
    if args.dry_run:
        for cmd in launcher.runner.history:
            sys.stdout.write(shlex.join(cmd) + "\n")
    else:
        sys.stdout.write(f"{args.command}: {result.get('session_name', config.session_name)}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``launch``, ``status``, ``download``, or ``stop`` with single-site loguru handling."""
    return ExceptionHandler.run(lambda: _run_cli(argv), context="helion-colab")


if __name__ == "__main__":
    raise SystemExit(main())
