#!/usr/bin/env bash
# Set up uv (persisted in ~/.bashrc), sync Helion env, auto-install FA2/FA4 by GPU arch,
# install Docker (if missing), and build the Helion CUDA Docker image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="${HELION_DOCKER_IMAGE:-helion-cuda:cu124}"
BASHRC="${HOME}/.bashrc"
UV_PATH_LINE='export PATH="$HOME/.local/bin:$PATH"'

log() {
  printf '[helion-setup] %s\n' "$*"
}

# 1. Install uv if missing, persist to ~/.bashrc, and activate immediately.
if command -v uv >/dev/null 2>&1; then
  log "uv already installed: $(uv --version)"
else
  log "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
touch "${BASHRC}"
if ! grep -Fq '.local/bin' "${BASHRC}"; then
  printf '\n# Added by Helion scripts/setup.sh\n%s\n' "${UV_PATH_LINE}" >> "${BASHRC}"
  log "Added uv PATH entry to ${BASHRC}."
fi
# shellcheck source=/dev/null
source "${BASHRC}" 2>/dev/null || true
log "Active uv: $(uv --version)"

# 2. Sync Helion environment with uv.
log "Running uv sync in ${REPO_ROOT}..."
(cd "${REPO_ROOT}" && uv sync)
if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.venv/bin/activate"
  log "Activated virtualenv: ${REPO_ROOT}/.venv"
fi

# 3. Auto-install FlashAttention based on GPU compute capability.
if command -v nvidia-smi >/dev/null 2>&1; then
  COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')"
  MAJOR_CAP="${COMPUTE_CAP%%.*}"
  log "Detected GPU compute capability: ${COMPUTE_CAP:-unknown}"
  case "${MAJOR_CAP}" in
    8)
      log "Ampere (SM8x) detected — installing FlashAttention-2 via uv..."
      uv pip install --no-build-isolation "flash-attn>=2.7" || \
        log "WARNING: flash-attn install failed; PyTorch SDPA will be used."
      ;;
    9|10|12)
      log "Hopper/Blackwell (SM${MAJOR_CAP}x) detected — installing FlashAttention-4 via uv..."
      uv pip install --no-build-isolation "flash-attn-4>=4.0.0b1" || \
        log "WARNING: flash-attn-4 install failed; PyTorch SDPA will be used."
      ;;
    *)
      log "Compute cap '${COMPUTE_CAP}' does not match Ampere/Hopper/Blackwell; skipping FA install (SDPA will be used)."
      ;;
  esac
else
  log "nvidia-smi not found; skipping FlashAttention install."
fi

# 4. Install Docker if missing (Linux via official convenience script).
if command -v docker >/dev/null 2>&1; then
  log "Docker already installed: $(docker --version)"
else
  if [[ "$(uname -s)" != "Linux" ]]; then
    log "ERROR: Automatic Docker install is only supported on Linux. Install Docker Desktop manually." >&2
    exit 1
  fi
  log "Installing Docker..."
  curl -fsSL https://get.docker.com | sh
  if command -v usermod >/dev/null 2>&1 && [[ "${EUID}" -ne 0 ]] && [[ -n "${USER:-}" ]]; then
    sudo usermod -aG docker "${USER}" || true
    log "Added '${USER}' to the docker group (log out and back in if needed)."
  fi
  log "Installed Docker: $(docker --version)"
fi

# 5. Build the Helion Docker image.
log "Building Docker image '${IMAGE_TAG}' from ${REPO_ROOT}..."
docker build -t "${IMAGE_TAG}" "${REPO_ROOT}"

log "Setup complete!"
log "  uv:     $(uv --version)"
log "  docker: $(docker --version)"
log "  image:  ${IMAGE_TAG}"
log "Tip: run 'source scripts/setup.sh' so PATH and .venv stay active in your current shell."
