#!/usr/bin/env bash
# Set up uv, Docker (if missing), and build the Helion CUDA Docker image.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="${HELION_DOCKER_IMAGE:-helion-cuda:cu124}"

log() {
  printf '[helion-setup] %s\n' "$*"
}

# 1. Install uv if missing.
if command -v uv >/dev/null 2>&1; then
  log "uv already installed: $(uv --version)"
else
  log "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
  log "Installed uv: $(uv --version)"
fi

# 2. Install Docker if missing (Linux via official convenience script).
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

# 3. Build the Helion Docker image.
log "Building Docker image '${IMAGE_TAG}' from ${REPO_ROOT}..."
docker build -t "${IMAGE_TAG}" "${REPO_ROOT}"

log "Setup complete!"
log "  uv:     $(uv --version)"
log "  docker: $(docker --version)"
log "  image:  ${IMAGE_TAG}"
