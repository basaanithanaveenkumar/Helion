# Google Colab CLI Launcher Guide

Helion wraps [`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) (Apache-2.0) so you can run training recipes on Colab GPUs/TPUs straight from your terminal, with **Google Drive mounted by default**, automatic Drive backups, and local artifact downloads on completion or interrupt.

## 1. Install `google-colab-cli`
```bash
uv tool install google-colab-cli
# or: pip install google-colab-cli
```

## 2. Configure [configs/cloud/colab.yaml](../../configs/cloud/colab.yaml)
```yaml
type: colab
session_name: helion-pretrain
gpu: T4                 # T4 | L4 | A100 | H100 | null
high_mem: true
auth_mode: oauth2       # oauth2 | adc
mount_drive: true       # mounted by default
drive_mount_path: /content/drive
save_to_drive: true     # copies outputs/ into Google Drive
drive_output_dir: /content/drive/MyDrive/helion/outputs
remote_repo_dir: /content/Helion
remote_output_dir: /content/Helion/outputs
local_output_dir: outputs/runs
recipe_config: configs/recipes/pretrain.yaml
download_on_complete: true
stop_on_complete: true
```

## 3. Commands
```bash
# Preview exact commands without allocating a runtime
helion-colab launch --config configs/cloud/colab.yaml --dry-run

# Launch session -> mount Drive -> run recipe -> save to Drive -> download outputs -> stop
helion-colab launch --config configs/cloud/colab.yaml

# Check active sessions
helion-colab status --config configs/cloud/colab.yaml

# Download outputs manually
helion-colab download --config configs/cloud/colab.yaml

# Download outputs then terminate session
helion-colab stop --config configs/cloud/colab.yaml
```
You can also launch directly through `python -m helion.cli.run --config configs/cloud/colab.yaml`.
