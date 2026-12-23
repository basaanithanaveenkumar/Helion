"""Registered Google Colab CLI launcher with Drive mounting and output download."""

import shlex
import signal
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import ValidationError

from helion.cloud.colab.colab_config import ColabConfig
from helion.cloud.colab.colab_runner import ColabRunner
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAUNCHERS


@LAUNCHERS.register("colab")
class ColabLauncher:
    """Provisions a Colab runtime via ``colab`` CLI, mounts Drive, runs Helion, and syncs out."""

    def __init__(
        self,
        config: ColabConfig | None = None,
        runner: ColabRunner | None = None,
        dry_run: bool = False,
        **kwargs: Any,
    ) -> None:
        """Build launcher from ``ColabConfig`` or keyword fields (for ``LAUNCHERS.build``)."""
        if config is not None and kwargs:
            raise ValueError("Pass either 'config' or keyword fields, not both.")
        if runner is not None and dry_run and not runner.dry_run:
            raise ValueError("Cannot pass dry_run=True with a non-dry-run ColabRunner.")
        if config is not None:
            self.config = config
        else:
            try:
                self.config = ColabConfig.model_validate(kwargs)
            except ValidationError as exc:
                raise ConfigSchemaError(f"Invalid ColabLauncher config: {exc}") from exc
        self.dry_run = runner.dry_run if runner is not None else dry_run
        self.runner = runner if runner is not None else ColabRunner(dry_run=dry_run)

    def _base(self) -> list[str]:
        return ["colab", f"--auth={self.config.auth_mode}"]

    def build_new_command(self) -> list[str]:
        """Return ``colab new`` command provisioning the configured runtime."""
        cfg = self.config
        cmd = [*self._base(), "new", "-s", cfg.session_name]
        if cfg.gpu:
            cmd.extend(["--gpu", cfg.gpu])
        elif cfg.tpu:
            cmd.extend(["--tpu", cfg.tpu])
        if cfg.high_mem:
            cmd.append("--high-mem")
        return cmd

    def build_mount_drive_command(self) -> tuple[list[str], str]:
        """Return ``colab exec`` command and Python code mounting Google Drive."""
        code = (
            "from google.colab import drive\n"
            f"drive.mount({self.config.drive_mount_path!r})\n"
        )
        return [*self._base(), "exec", "-s", self.config.session_name], code

    def build_train_command(self) -> list[str]:
        """Return ``colab ssh`` command running the configured Helion recipe."""
        cfg = self.config
        repo = shlex.quote(cfg.remote_repo_dir)
        recipe = shlex.quote(cfg.recipe_config)
        parts = [f"cd {repo}"]
        if cfg.install_package:
            parts.append("pip install -q -e .")
        parts.append(f"python -m helion.cli.run --config {recipe}")
        if cfg.mount_drive and cfg.save_to_drive:
            dst = shlex.quote(cfg.drive_output_dir)
            src = shlex.quote(cfg.remote_output_dir)
            parts.append(f"mkdir -p {dst} && cp -r {src}/. {dst}/")
        return [
            *self._base(), "ssh", "-s", cfg.session_name, "--",
            "bash", "-lc", " && ".join(parts),
        ]

    def _run_with_signal_trap(self, train_cmd: list[str]) -> bool:
        prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        sig_seen: int | None = None

        def _handle(signum: int, _frame: Any) -> None:
            nonlocal sig_seen
            sig_seen = signum
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        try:
            self.runner.run(train_cmd, capture_output=False)
            return False
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            logger.warning(f"Colab run interrupted ({sig_seen}); syncing outputs before stop.")
            self.stop()
            return True
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    def launch(self) -> dict[str, Any]:
        """Create session, mount Drive (default), train, save/download outputs, and stop."""
        new_cmd = self.build_new_command()
        self.runner.run(new_cmd)
        if self.config.mount_drive:
            mount_cmd, mount_code = self.build_mount_drive_command()
            self.runner.run(mount_cmd, stdin_text=mount_code)
        train_cmd = self.build_train_command()
        interrupted = self._run_with_signal_trap(train_cmd)
        if not interrupted:
            if self.config.download_on_complete:
                self.download()
            if self.config.stop_on_complete:
                self.runner.run([*self._base(), "stop", "-s", self.config.session_name])
        return {"session_name": self.config.session_name, "interrupted": interrupted}

    def status(self) -> dict[str, Any]:
        """List active Colab sessions via ``colab sessions``."""
        _, stdout = self.runner.run([*self._base(), "sessions"])
        return {"session_name": self.config.session_name, "status": stdout.strip() or "DRY_RUN"}

    def download(self) -> dict[str, Any]:
        """Download remote output directory to ``local_output_dir``."""
        local_dir = Path(self.config.local_output_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            *self._base(), "download", "-s", self.config.session_name,
            self.config.remote_output_dir, str(local_dir),
        ]
        self.runner.run(cmd)
        return {"local_output_dir": str(local_dir), "command": cmd}

    def stop(self) -> dict[str, Any]:
        """Download outputs first (if enabled), then stop the Colab session."""
        dl = self.download() if self.config.download_on_complete else None
        cmd = [*self._base(), "stop", "-s", self.config.session_name]
        self.runner.run(cmd)
        return {"session_name": self.config.session_name, "download": dl, "command": cmd}
