"""Registered Race Engineering GPU pod launcher for Helion runs."""

import re
import shlex
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import ValidationError

from helion.cloud.race.race_cli_runner import RaceCliRunner
from helion.cloud.race.race_config import RaceConfig
from helion.core.errors.cloud_tool_error import CloudToolError
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAUNCHERS

_SSH_ENDPOINT_RE = re.compile(r"ssh\s+-p\s+(\d+)\s+[\w.-]+@([\w.-]+)")


@LAUNCHERS.register("race")
class RaceLauncher:
    """Manages Race Engineering GPU pods via ``race-cli``, SSH training, and SCP sync."""

    config: RaceConfig
    runner: RaceCliRunner

    def __init__(
        self,
        config: RaceConfig | None = None,
        runner: RaceCliRunner | None = None,
        dry_run: bool = False,
        **kwargs: Any,
    ) -> None:
        """Build launcher from ``RaceConfig`` or keyword fields (for ``LAUNCHERS.build``)."""
        if config is not None and kwargs:
            raise ValueError("Pass either 'config' or keyword fields, not both.")
        if runner is not None and dry_run and not runner.dry_run:
            raise ValueError("Cannot pass dry_run=True with a non-dry-run RaceCliRunner.")
        if config is not None:
            self.config = config
        else:
            try:
                self.config = RaceConfig.model_validate(kwargs)
            except ValidationError as exc:
                raise ConfigSchemaError(f"Invalid RaceLauncher config: {exc}") from exc
        self.dry_run = runner.dry_run if runner is not None else dry_run
        self.runner = runner if runner is not None else RaceCliRunner(dry_run=dry_run)

    @staticmethod
    def parse_ssh_endpoint(status_text: str) -> tuple[str, int] | None:
        """Extract ``(host, port)`` from ``race status`` output containing an SSH command."""
        match = _SSH_ENDPOINT_RE.search(status_text)
        if not match:
            return None
        return match.group(2), int(match.group(1))

    def build_deploy_command(self) -> list[str]:
        """Return the ``race deploy`` argv list."""
        cfg = self.config
        cmd = [
            "race", "deploy",
            "--gpu", str(cfg.gpu_slice_id),
            "--template", str(cfg.template_id),
            "--disk", str(cfg.disk_gb),
            "--name", cfg.pod_name,
        ]
        if cfg.storage_ids:
            cmd.extend(["--storage", ",".join(str(sid) for sid in cfg.storage_ids)])
        return cmd

    def build_train_ssh_command(self, host: str, port: int) -> list[str]:
        """Return the ``ssh`` argv list launching ``helion-train`` inside ``remote_repo_dir``."""
        cfg = self.config
        repo = shlex.quote(cfg.remote_repo_dir)
        train_cfg = shlex.quote(cfg.train_config)
        remote_cmd = f"cd {repo} && helion-train --config {train_cfg}"
        return ["ssh", "-p", str(port), f"{cfg.ssh_user}@{host}", remote_cmd]

    def build_sync_scp_command(self, host: str, port: int) -> list[str]:
        """Return the ``scp -r`` argv list pulling remote outputs into ``local_output_dir``."""
        cfg = self.config
        remote_path = f"{cfg.remote_repo_dir.rstrip('/')}/{cfg.remote_output_dir.strip('/')}"
        return ["scp", "-r", "-P", str(port), f"{cfg.ssh_user}@{host}:{remote_path}", cfg.local_output_dir]  # noqa: E501

    def _resolve_endpoint(
        self, pod_id: str | None, host: str | None, port: int | None
    ) -> tuple[str, int]:
        resolved_host = host or self.config.ssh_host
        resolved_port = port or self.config.ssh_port
        if resolved_host and resolved_port:
            return resolved_host, resolved_port
        if not pod_id:
            raise CloudToolError("Pass --pod-id or set ssh_host and ssh_port in RaceConfig.")
        _, out = self.runner.run(["race", "status", pod_id])
        parsed = self.parse_ssh_endpoint(out)
        if parsed is None:
            if self.dry_run:
                return "<HOST>", 32768
            raise CloudToolError(
                f"Could not parse SSH endpoint from 'race status {pod_id}' output."
            )
        return parsed

    def deploy(self) -> dict[str, Any]:
        """Deploy a new Race Engineering GPU pod."""
        cmd = self.build_deploy_command()
        _, stdout = self.runner.run(cmd)
        return {"pod_name": self.config.pod_name, "command": cmd, "output": stdout.strip()}

    def gpus(self) -> dict[str, Any]:
        """List available GPU slice IDs via ``race gpus``."""
        cmd = ["race", "gpus"]
        _, stdout = self.runner.run(cmd)
        return {"command": cmd, "output": stdout}

    def templates(self) -> dict[str, Any]:
        """List built-in templates via ``race templates``."""
        cmd = ["race", "templates"]
        _, stdout = self.runner.run(cmd)
        return {"command": cmd, "output": stdout}

    def storage(self) -> dict[str, Any]:
        """List persistent storage volumes via ``race storage``."""
        cmd = ["race", "storage"]
        _, stdout = self.runner.run(cmd)
        return {"command": cmd, "output": stdout}

    def list_pods(self) -> dict[str, Any]:
        """List existing pods via ``race list``."""
        cmd = ["race", "list"]
        _, stdout = self.runner.run(cmd)
        return {"command": cmd, "output": stdout}

    def status(self, pod_id: str) -> dict[str, Any]:
        """Check pod deploy state and SSH endpoint via ``race status <pod_id>``."""
        cmd = ["race", "status", pod_id]
        _, stdout = self.runner.run(cmd)
        return {"pod_id": pod_id, "command": cmd, "output": stdout, "ssh": self.parse_ssh_endpoint(stdout)}  # noqa: E501

    def train(
        self, pod_id: str | None = None, host: str | None = None, port: int | None = None
    ) -> dict[str, Any]:
        """Run ``helion-train`` on the pod over SSH."""
        ssh_host, ssh_port = self._resolve_endpoint(pod_id, host, port)
        cmd = self.build_train_ssh_command(ssh_host, ssh_port)
        self.runner.run(cmd, capture_output=False)
        return {"pod_id": pod_id, "host": ssh_host, "port": ssh_port, "command": cmd}

    def sync(
        self, pod_id: str | None = None, host: str | None = None, port: int | None = None
    ) -> dict[str, Any]:
        """Download remote training outputs locally via ``scp -r``."""
        ssh_host, ssh_port = self._resolve_endpoint(pod_id, host, port)
        Path(self.config.local_output_dir).mkdir(parents=True, exist_ok=True)
        cmd = self.build_sync_scp_command(ssh_host, ssh_port)
        self.runner.run(cmd)
        return {"pod_id": pod_id, "host": ssh_host, "port": ssh_port, "command": cmd}

    def pause(self, pod_id: str) -> dict[str, Any]:
        """Pause a running pod via ``race pause <pod_id>``."""
        cmd = ["race", "pause", pod_id]
        _, stdout = self.runner.run(cmd)
        return {"pod_id": pod_id, "action": "pause", "command": cmd, "output": stdout}

    def resume(self, pod_id: str) -> dict[str, Any]:
        """Resume a paused pod via ``race resume <pod_id>``."""
        cmd = ["race", "resume", pod_id]
        _, stdout = self.runner.run(cmd)
        return {"pod_id": pod_id, "action": "resume", "command": cmd, "output": stdout}

    def terminate(self, pod_id: str) -> dict[str, Any]:
        """Permanently destroy a pod via ``race terminate <pod_id> --yes``."""
        cmd = ["race", "terminate", pod_id, "--yes"]
        _, stdout = self.runner.run(cmd)
        return {"pod_id": pod_id, "action": "terminate", "command": cmd, "output": stdout}

    def stop(
        self, pod_id: str, host: str | None = None, port: int | None = None
    ) -> dict[str, Any]:
        """Sync outputs locally via SCP first, then pause or terminate the pod."""
        sync_res = self.sync(pod_id=pod_id, host=host, port=port)
        if self.config.pause_on_stop:
            logger.info(f"Pausing Race pod {pod_id} after syncing outputs.")
            stop_res = self.pause(pod_id)
        else:
            logger.warning(f"Terminating Race pod {pod_id} after syncing outputs.")
            stop_res = self.terminate(pod_id)
        return {"sync": sync_res, "stop": stop_res}
