"""Registered Google Cloud Compute Engine GPU launcher for Helion runs."""

import shlex
import signal
from typing import Any

from loguru import logger
from pydantic import ValidationError

from helion.cloud.gcp.gcloud_runner import GcloudRunner
from helion.cloud.gcp.gcp_config import GcpConfig
from helion.cloud.gcp.gcs_sync import GcsSync
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LAUNCHERS


@LAUNCHERS.register("gcp")
class GcpLauncher:
    """Manages Spot/on-demand GCE GPU VMs with sync-before-stop artifact safety."""

    config: GcpConfig
    runner: GcloudRunner

    def __init__(
        self,
        config: GcpConfig | None = None,
        runner: GcloudRunner | None = None,
        dry_run: bool = False,
        **kwargs: Any,
    ) -> None:
        """Build launcher from ``GcpConfig`` or keyword fields (for ``LAUNCHERS.build``)."""
        if config is not None and kwargs:
            raise ValueError("Pass either 'config' or keyword fields, not both.")
        if runner is not None and dry_run and not runner.dry_run:
            raise ValueError("Cannot pass dry_run=True with a non-dry-run GcloudRunner.")
        if config is not None:
            self.config = config
        else:
            try:
                self.config = GcpConfig.model_validate(kwargs)
            except ValidationError as exc:
                raise ConfigSchemaError(f"Invalid GcpLauncher config: {exc}") from exc
        self.dry_run = runner.dry_run if runner is not None else dry_run
        self.runner = runner if runner is not None else GcloudRunner(dry_run=dry_run)
        self.gcs_sync = GcsSync(self.runner)

    def build_create_command(self) -> list[str]:
        """Return the ``gcloud compute instances create`` argv list."""
        cfg = self.config
        cmd = [
            "gcloud", "compute", "instances", "create", cfg.instance_name,
            f"--project={cfg.project_id}", f"--zone={cfg.zone}",
            f"--machine-type={cfg.machine_type}",
            f"--accelerator=type={cfg.accelerator_type},count={cfg.accelerator_count}",
            f"--image-family={cfg.image_family}", f"--image-project={cfg.image_project}",
            f"--boot-disk-size={cfg.boot_disk_size_gb}GB",
            "--maintenance-policy=TERMINATE", "--scopes=cloud-platform",
        ]
        if cfg.spot:
            cmd.append("--provisioning-model=SPOT")
        if cfg.max_run_hours is not None:
            cmd.append(f"--max-run-duration={int(round(cfg.max_run_hours * 3600))}s")
        return cmd

    def build_train_ssh_command(self) -> list[str]:
        """Return the ``gcloud compute ssh`` argv list launching ``helion-train``."""
        cfg = self.config
        repo = shlex.quote(cfg.remote_repo_dir)
        train_cfg = shlex.quote(cfg.train_config)
        remote_cmd = f"cd {repo} && helion-train --config {train_cfg}"
        return [
            "gcloud", "compute", "ssh", cfg.instance_name,
            f"--project={cfg.project_id}", f"--zone={cfg.zone}",
            f"--command={remote_cmd}",
        ]

    def _run_with_signal_trap(self, ssh_cmd: list[str]) -> bool:
        """Run remote training SSH command, calling ``stop()`` safely on SIGINT/SIGTERM."""
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)
        received_sig: int | None = None

        def _handle_stop(signum: int, _frame: Any) -> None:
            # Raise only from the signal handler so stop()/logging never run re-entrantly.
            nonlocal received_sig
            received_sig = signum
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
        try:
            self.runner.run(ssh_cmd, capture_output=False)
            return False
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            sig_label = f"signal {received_sig}" if received_sig is not None else "interrupt"
            logger.warning(f"Received {sig_label}; syncing outputs before stopping VM.")
            self.stop()
            return True
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    def launch(self) -> dict[str, Any]:
        """Create VM and execute remote training with SIGINT/SIGTERM sync-before-stop trap."""
        create_cmd = self.build_create_command()
        self.runner.run(create_cmd)
        ssh_cmd = self.build_train_ssh_command()
        interrupted = self._run_with_signal_trap(ssh_cmd)
        return {
            "instance_name": self.config.instance_name,
            "create_command": create_cmd,
            "train_command": ssh_cmd,
            "interrupted": interrupted,
            "dry_run": self.dry_run,
        }

    def status(self) -> dict[str, Any]:
        """Query GCE instance status via ``gcloud compute instances describe``."""
        cfg = self.config
        cmd = [
            "gcloud", "compute", "instances", "describe", cfg.instance_name,
            f"--project={cfg.project_id}", f"--zone={cfg.zone}",
            "--format=value(status)",
        ]
        _, stdout = self.runner.run(cmd)
        state = stdout.strip() if stdout.strip() else ("DRY_RUN" if self.dry_run else "UNKNOWN")
        return {"instance_name": cfg.instance_name, "status": state, "command": cmd}

    def sync(self) -> dict[str, Any]:
        """Push remote outputs to GCS and pull them into ``local_output_dir``."""
        commands = self.gcs_sync.download_outputs(self.config)
        return {
            "gcs_uri": self.config.gcs_run_uri(),
            "local_output_dir": self.config.local_output_dir,
            "commands": commands,
        }

    def stop(self) -> dict[str, Any]:
        """Download outputs locally first, then stop or delete the VM.

        If ``sync()`` raises ``CloudToolError``, the VM is NOT stopped or deleted.
        """
        sync_result = self.sync()
        cfg = self.config
        action = "delete" if cfg.delete_on_stop else "stop"
        stop_cmd = [
            "gcloud", "compute", "instances", action, cfg.instance_name,
            f"--project={cfg.project_id}", f"--zone={cfg.zone}", "--quiet",
        ]
        self.runner.run(stop_cmd)
        return {
            "instance_name": cfg.instance_name,
            "action": action,
            "sync": sync_result,
            "command": stop_cmd,
        }
