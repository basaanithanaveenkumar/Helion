# Environment Setup & Manual Hugging Face Push

## 1. Automated Setup (`scripts/setup.sh`)

Run the single setup script from the repository root (use `source` to keep `uv` and `.venv` active in your current shell):

```bash
source scripts/setup.sh
```

What it does:
1. Installs **`uv`** via `https://astral.sh/uv/install.sh` if missing, adds `$HOME/.local/bin` to `~/.bashrc` (idempotently), and sources it immediately.
2. Runs **`uv sync`** in the repo root and activates `.venv`.
3. Detects GPU architecture via `nvidia-smi`:
   - **Ampere (SM8x):** installs **FlashAttention-2** (`flash-attn>=2.7`) via `uv pip install --no-build-isolation`.
   - **Hopper / Blackwell (SM9x / SM10x / SM12x):** installs **FlashAttention-4** (`flash-attn-4>=4.0.0b1`) via `uv pip install --no-build-isolation`.
   - Other / no GPU: skips FA install (`flash_attention: auto` uses PyTorch SDPA).
4. Installs **Docker** via `https://get.docker.com` on Linux if not already installed (and adds the current user to the `docker` group when non-root).
5. Builds the Docker image (default tag: `helion-cuda:cu124`).

Override the image tag with `HELION_DOCKER_IMAGE`:

```bash
HELION_DOCKER_IMAGE=helion-cuda:custom source scripts/setup.sh
```

## 2. Manual Hugging Face Upload (`helion-hf-push`)

Training automatically syncs checkpoints and TensorBoard logs in the background when `hf_sync.enabled: true`. To manually push any run folder at any time:

```bash
# Push a run folder to the default private repo (basaanithanaveenkumar/helion)
helion-hf-push --output-dir outputs/runs/<run_folder>

# With custom repo / subfolder / visibility / patterns
helion-hf-push \
  --output-dir outputs/runs/<run_folder> \
  --repo-id basaanithanaveenkumar/helion \
  --path-in-repo my_run \
  --allow latest.pt best_*.pt "tb/**"
```

*(You can also pass `--public` to create a public repo, or invoke it via `uv run helion-hf-push ...`.)*

## 3. On-Demand Checkpoint Saving on Live Runs

- **Preferred (runs started on current `main`, PR #85+):**
  ```bash
  # Save checkpoint + push to HF immediately and keep training
  kill -USR1 <TRAINING_PID>

  # Save checkpoint + push to HF immediately and stop cleanly
  kill -TERM <TRAINING_PID>
  ```
- **Legacy single-GPU run already in progress (before PR #85):**
  Use [`scripts/live_set_save_interval.sh`](../../scripts/live_set_save_interval.sh) to mutate `Trainer.config.save_every_steps` in memory via `sudo gdb` (use with caution — `gdb` injection can deadlock if attached mid-lock):
  ```bash
  # 1. Find the main GPU Python PID
  nvidia-smi

  # 2. Update save_every_steps to 1000
  ./scripts/live_set_save_interval.sh <TRAINING_PID> 1000
  ```
