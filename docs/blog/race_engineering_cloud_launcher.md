# Running Helion Training on Race Engineering GPU Pods (`helion-race`)

## Why

Training multi-billion-parameter looped Transformers (like `helion_8b_elr_looped` with `seq_len = 8192`) is slow on a single 12 GB RTX 3060. **Race Engineering** (`raceengineering.ai`) offers on-demand H100 (80 GB) and H200 (141 GB) pods over SSH, controlled via the official `race-cli` package.

Before this integration, launching on Race required manually looking up slice/template IDs, running `race deploy`, parsing dynamic SSH ports from `race status`, running `helion-train`, downloading checkpoints with `scp`, and remembering to pause the pod before billing kept running.

## What

Helion now includes a registered **`"race"`** launcher mirroring [`src/helion/cloud/gcp/`](../../src/helion/cloud/gcp/) and exposed via the **`helion-race`** CLI entry point:

- [`RaceConfig`](../../src/helion/cloud/race/race_config.py) — strict Pydantic YAML config (`configs/cloud/race.yaml`).
- [`RaceCliRunner`](../../src/helion/cloud/race/race_cli_runner.py) — subprocess wrapper for `race`, `ssh`, and `scp` with `--dry-run` support.
- [`RaceLauncher`](../../src/helion/cloud/race/race_launcher.py) — `@LAUNCHERS.register("race")` with automatic SSH endpoint parsing and **sync-before-pause/terminate** safety.
- [`helion-race`](../../src/helion/cli/race.py) — thin CLI supporting `gpus`, `templates`, `storage`, `deploy`, `list`, `status`, `train`, `sync`, `pause`, `resume`, `terminate`, and `stop`.
- Unit tests: `9 passed in 1.48s` (`tests/cloud/race/` + `tests/cli/test_race.py`). No live paid Race pod run has been executed yet.

---

## How it works

```mermaid
flowchart LR
    A["race login --key rk_..."] --> B["helion-race gpus / templates / storage"]
    B --> C["helion-race deploy --config configs/cloud/race.yaml"]
    C --> D["helion-race status <pod_id>\n(parses ssh -p PORT user@HOST)"]
    D --> E["helion-race train --pod-id <pod_id>\n(runs helion-train over SSH)"]
    E --> F["helion-race stop --pod-id <pod_id>\n(1. scp sync outputs -> 2. pause/terminate)"]
```

Every `train`, `sync`, and `stop` call re-reads the pod's current SSH host and port from `race status <pod_id>`, because Race changes the SSH port whenever a paused pod is resumed.

---

## Step-by-step usage guide

```bash
# 1. Install Helion entry points + Race CLI
uv pip install -e .
pip install race-cli

# 2. Log in with your Race API key (stored in your OS credential store)
race login --key rk_xxxxxxxxxxxxxxxxxxxxxxxx

# 3. Discover available GPU slice IDs, templates, and persistent storage volumes
helion-race gpus       # use SLICE ID (e.g. 17 = H100 80GB, 23 = H200 141GB)
helion-race templates  # use TEMPLATE ID (e.g. 1 = Jupyter PyTorch)
helion-race storage    # optional persistent volume ID(s)

# 4. Configure configs/cloud/race.yaml (defaults to helion_8b_elr_looped.yaml)

# 5. Dry-run first (prints exact commands without spending credits)
helion-race deploy --config configs/cloud/race.yaml --dry-run

# 6. Deploy pod and check status
helion-race deploy --config configs/cloud/race.yaml
helion-race list
helion-race status <pod_id>

# 7. Start training over SSH
helion-race train --config configs/cloud/race.yaml --pod-id <pod_id>

# 8. Pull checkpoints/logs locally via SCP
helion-race sync --config configs/cloud/race.yaml --pod-id <pod_id>

# 9. Sync outputs FIRST, then pause (compute billing stops) or terminate
helion-race stop --config configs/cloud/race.yaml --pod-id <pod_id>

# Later: resume or permanently destroy
helion-race resume --config configs/cloud/race.yaml --pod-id <pod_id>
helion-race terminate --config configs/cloud/race.yaml --pod-id <pod_id>
```

---

## Honest limits & open items

- **Not yet tested on a live paid Race pod:** verified with unit tests and `--dry-run` command generation only.
- **Race CLI limitations (upstream):** custom templates (deploy/resume), spot GPU instances, and creating/resizing/deleting persistent storage volumes are not yet supported by `race-cli` (use the web dashboard or REST API).
- **Manual repo setup on the pod:** ensure your SSH public key is added in Race Account Settings and Helion is cloned/installed at `remote_repo_dir` (default `/workspace/Helion`) before calling `helion-race train`.
