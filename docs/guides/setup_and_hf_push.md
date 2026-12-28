# Environment Setup & Manual Hugging Face Push

## 1. Automated Setup (`scripts/setup.sh`)

Run the single setup script from the repository root to install `uv` and Docker (if missing) and build the Helion CUDA image:

```bash
./scripts/setup.sh
```

What it does:
1. Installs **`uv`** via `https://astral.sh/uv/install.sh` if not already on `PATH`.
2. Installs **Docker** via `https://get.docker.com` on Linux if not already installed (and adds the current user to the `docker` group when non-root).
3. Builds the Docker image (default tag: `helion-cuda:cu124`).

Override the image tag with `HELION_DOCKER_IMAGE`:

```bash
HELION_DOCKER_IMAGE=helion-cuda:custom ./scripts/setup.sh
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
