"""GCS artifact synchronization helper for downloading remote training outputs."""

import shlex
from pathlib import Path

from helion.cloud.gcp.gcloud_runner import GcloudRunner
from helion.cloud.gcp.gcp_config import GcpConfig


class GcsSync:
    """Synchronizes remote VM ``outputs/runs`` through GCS down to the local machine."""

    def __init__(self, runner: GcloudRunner) -> None:
        """Bind a ``GcloudRunner`` used to invoke ``gcloud`` commands."""
        self.runner = runner

    def push_remote_to_gcs(self, config: GcpConfig) -> list[str]:
        """Run SSH rsync pushing ``<remote_repo_dir>/<remote_output_dir>`` to GCS."""
        remote_dir = f"{config.remote_repo_dir.rstrip('/')}/{config.remote_output_dir.strip('/')}"
        gcs_uri = config.gcs_run_uri()
        rsync_cmd = (
            f"gcloud storage rsync --recursive {shlex.quote(remote_dir)} {shlex.quote(gcs_uri)}"
        )
        cmd = [
            "gcloud", "compute", "ssh", config.instance_name,
            f"--project={config.project_id}",
            f"--zone={config.zone}",
            f"--command={rsync_cmd}",
        ]
        self.runner.run(cmd)
        return cmd

    def pull_gcs_to_local(self, config: GcpConfig) -> list[str]:
        """Create ``local_output_dir`` and rsync ``gcs_run_uri()`` down to local disk."""
        local_dir = Path(config.local_output_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "gcloud", "storage", "rsync", "--recursive",
            config.gcs_run_uri(),
            str(local_dir),
        ]
        self.runner.run(cmd)
        return cmd

    def download_outputs(self, config: GcpConfig) -> list[list[str]]:
        """Push remote outputs to GCS and then pull GCS outputs to local disk."""
        push_cmd = self.push_remote_to_gcs(config)
        pull_cmd = self.pull_gcs_to_local(config)
        return [push_cmd, pull_cmd]
