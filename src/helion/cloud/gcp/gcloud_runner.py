"""Subprocess wrapper around the ``gcloud`` CLI with dry-run support."""

import shlex
import shutil
import subprocess

from loguru import logger

from helion.core.errors.cloud_tool_error import CloudToolError


class GcloudRunner:
    """Executes ``gcloud`` commands via ``subprocess.run`` or records them in dry-run mode."""

    history: list[list[str]]

    def __init__(self, dry_run: bool = False) -> None:
        """Initialize runner with optional ``dry_run`` mode."""
        self.dry_run = dry_run
        self.history = []

    def run(self, command: list[str], capture_output: bool = True) -> tuple[int, str]:
        """Run ``command`` and return ``(returncode, stdout)``.

        When ``dry_run=True``, appends ``command`` to ``history``, logs it, and returns
        ``(0, "")`` without requiring ``gcloud`` to be installed.
        When ``dry_run=False``, raises ``CloudToolError`` if ``gcloud`` is missing or
        the command exits non-zero.
        """
        argv = [str(part) for part in command]
        self.history.append(argv)
        if self.dry_run:
            logger.info(f"[dry-run] {shlex.join(argv)}")
            return 0, ""
        binary = argv[0] if argv else "gcloud"
        if shutil.which(binary) is None:
            raise CloudToolError(
                f"Required cloud CLI '{binary}' was not found on PATH. "
                "Install the Google Cloud SDK or pass --dry-run."
            )
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=capture_output,
            text=True,
        )
        stdout = proc.stdout or "" if capture_output else ""
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip() if capture_output else ""
            detail = f" Details: {stderr}" if stderr else ""
            raise CloudToolError(
                f"Command failed (exit {proc.returncode}): {' '.join(argv)}.{detail}"
            )
        return proc.returncode, stdout
