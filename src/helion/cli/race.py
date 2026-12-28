"""CLI entry point ``helion-race`` for Race Engineering GPU pods."""

import argparse
import shlex
import sys
from collections.abc import Sequence

from helion.cloud.race.race_config import RaceConfig
from helion.cloud.race.race_launcher import RaceLauncher
from helion.logging_utils.exception_handler import ExceptionHandler

_NO_CONFIG_CMDS = ("gpus", "templates", "storage", "list")
_POD_CMDS = ("status", "pause", "resume", "terminate", "stop")
_SSH_CMDS = ("train", "sync", "stop")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helion-race", description="Helion Race Engineering GPU pod launcher CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("deploy", *_NO_CONFIG_CMDS, *_POD_CMDS, "train", "sync"):
        p = sub.add_parser(cmd)
        p.add_argument(
            "--config",
            required=cmd not in _NO_CONFIG_CMDS,
            default=None,
            help="Path to RaceConfig YAML file.",
        )
        p.add_argument("--dry-run", action="store_true", help="Print commands without running.")
        if cmd in _POD_CMDS or cmd in _SSH_CMDS:
            p.add_argument(
                "--pod-id",
                required=cmd in _POD_CMDS,
                default=None,
                help="Race Engineering pod ID.",
            )
        if cmd in _SSH_CMDS:
            p.add_argument("--ssh-host", default=None, help="Override SSH host from race status.")
            p.add_argument("--ssh-port", type=int, default=None, help="Override SSH port.")
    return parser


def _make_launcher(args: argparse.Namespace) -> RaceLauncher:
    if args.config:
        cfg = RaceConfig.from_yaml(args.config)
    else:
        cfg = RaceConfig(gpu_slice_id=1, template_id=1)
    return RaceLauncher(config=cfg, dry_run=bool(args.dry_run))


def _dispatch(launcher: RaceLauncher, args: argparse.Namespace) -> dict[str, object]:
    cmd = args.command
    if cmd == "list":
        return launcher.list_pods()
    if cmd in ("deploy", "gpus", "templates", "storage"):
        return getattr(launcher, cmd)()
    if cmd in ("status", "pause", "resume", "terminate"):
        return getattr(launcher, cmd)(args.pod_id)
    if cmd in ("train", "sync"):
        return getattr(launcher, cmd)(
            pod_id=args.pod_id, host=args.ssh_host, port=args.ssh_port
        )
    return launcher.stop(pod_id=args.pod_id, host=args.ssh_host, port=args.ssh_port)


def _run_cli(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    launcher = _make_launcher(args)
    result = _dispatch(launcher, args)
    if args.dry_run:
        for cmd in launcher.runner.history:
            sys.stdout.write(shlex.join(cmd) + "\n")
    elif isinstance(result.get("output"), str) and result["output"]:
        sys.stdout.write(result["output"] + "\n")
    else:
        sys.stdout.write(f"{args.command}: ok\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``helion-race`` subcommands with single-site exception handling."""
    return ExceptionHandler.run(lambda: _run_cli(argv), context="helion-race")


if __name__ == "__main__":
    raise SystemExit(main())
