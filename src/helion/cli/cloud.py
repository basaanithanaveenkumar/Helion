"""CLI entry point ``helion-cloud`` for launching, monitoring, syncing, and stopping VMs."""

import argparse
import shlex
import sys
from collections.abc import Sequence

from helion.cloud.gcp.gcp_config import GcpConfig
from helion.cloud.gcp.gcp_launcher import GcpLauncher
from helion.logging_utils.exception_handler import ExceptionHandler


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="helion-cloud", description="Helion GCP launcher CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("launch", "status", "stop", "sync"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to GcpConfig YAML file.")
        p.add_argument("--dry-run", action="store_true", help="Print gcloud commands without run.")
    return parser


def _run_cli(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = GcpConfig.from_yaml(args.config)
    launcher = GcpLauncher(config=config, dry_run=bool(args.dry_run))
    result = getattr(launcher, args.command)()
    if args.dry_run:
        for cmd in launcher.runner.history:
            sys.stdout.write(shlex.join(cmd) + "\n")
    elif args.command == "status":
        sys.stdout.write(
            f"status: {result.get('instance_name', config.instance_name)}="
            f"{result.get('status', 'UNKNOWN')}\n"
        )
    else:
        sys.stdout.write(f"{args.command}: {result.get('instance_name', config.instance_name)}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``launch``, ``status``, ``stop``, or ``sync`` with ``--config`` and ``--dry-run``."""
    return ExceptionHandler.run(lambda: _run_cli(argv), context="helion-cloud")


if __name__ == "__main__":
    raise SystemExit(main())
