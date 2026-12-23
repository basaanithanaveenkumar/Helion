"""Subprocess wrapper around ``googlecolab/google-colab-cli`` (``colab`` binary)."""

import shlex
import shutil
import subprocess

from loguru import logger

from helion.core.errors.cloud_tool_error import CloudToolError


class ColabRunner:
    """Executes ``colab`` CLI commands via ``subprocess.run`` or records them in dry-run mode."""

    history: list[list[str]]

    def __init__(self, dry_run: bool = False) -> None:
        """Initialize runner with optional ``dry_run`` mode."""
        self.dry_run = dry_run
        self.history = []

    def run(
        self,
        command: list[str],
        capture_output: bool = True,
        stdin_text: str | None = None,
    ) -> tuple[int, str]:
        """Run ``command`` and return ``(returncode, stdout)``."""
        argv = [str(part) for part in command]
        self.history.append(argv)
        if self.dry_run:
            logger.info(f"[dry-run] {shlex.join(argv)}")
            return 0, ""
        binary = argv[0] if argv else "colab"
        if shutil.which(binary) is None:
            raise CloudToolError(
                f"Required CLI '{binary}' was not found on PATH. "
                "Install with: uv tool install google-colab-cli (or pass --dry-run)."
            )
        proc = subprocess.run(
            argv,
            input=stdin_text,
            check=False,
            capture_output=capture_output,
            text=True,
        )
        stdout = proc.stdout or "" if capture_output else ""
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip() if capture_output else ""
            detail = f" Details: {stderr}" if stderr else ""
            raise CloudToolError(
                f"Command failed (exit {proc.returncode}): {shlex.join(argv)}.{detail}"
            )
        return proc.returncode, stdout
