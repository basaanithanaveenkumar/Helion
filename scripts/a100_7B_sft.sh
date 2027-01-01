#!/usr/bin/env bash
# Launch Helion 7B Dense ELR Looped + Variant D (elr_looped_moe) SFT in native BF16
# on a single A100 80GB (SM80) GPU with automatic dependency setup and HF auto-resume.
# Set SKIP_DEPS=1 to skip uv sync and optional dependency checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="configs/training/sft/helion_7b_mtp_elr_looped_moe_a100_bf16_sft.yaml"

log() {
  printf '[helion-a100-7b-sft] %s\n' "$*"
}

cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
  log "ERROR: 'uv' is not installed. Run scripts/setup.sh or install uv first." >&2
  exit 1
fi

if [[ "${SKIP_DEPS:-0}" != "1" ]]; then
  log "Syncing base environment with uv..."
  uv sync
fi
# Prevent subsequent `uv run` calls from pruning uv-pip-installed FA2/CCE.
export UV_NO_SYNC=1

if [[ "${SKIP_DEPS:-0}" != "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    MAJOR_CAP="${COMPUTE_CAP%%.*}"
    log "Detected GPU SM${COMPUTE_CAP:-unknown}"
    if [[ "${MAJOR_CAP}" == "8" ]]; then
      if ! uv run --no-sync python -c "from flash_attn import flash_attn_func" >/dev/null 2>&1; then
        log "Installing optional flash-attn>=2.7 (SM80)..."
        (uv pip install packaging wheel setuptools ninja && uv pip install --no-build-isolation "flash-attn>=2.7") || log "WARNING: FA2 install failed; falling back to PyTorch SDPA."
      fi
    else
      log "Skipping FlashAttention-2 install for SM${COMPUTE_CAP:-unknown}; PyTorch SDPA will be used."
    fi
  else
    log "WARNING: nvidia-smi not found; skipping FlashAttention install."
  fi

  if ! uv run --no-sync python -c "import cut_cross_entropy" >/dev/null 2>&1; then
    log "Installing optional cut-cross-entropy for fused linear CE (falls back to chunked CE if unavailable)..."
    uv pip install --no-cache "cut-cross-entropy" || log "WARNING: cut-cross-entropy install failed; built-in chunked CE will be used."
  fi
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
log "Public HF seed checkpoint:   basaanithanaveenkumar/helion/helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe/latest.pt"
log "SFT HF target folder:        basaanithanaveenkumar/helion/helion_7b_mtp_elr_looped_moe_a100_bf16_sft"
log "Precision: native BF16 (torch_titan_fp8.enabled=false for A100 SM80)"
log "Launching Helion 7B A100 BF16 SFT: ${CONFIG_PATH}"
exec uv run --no-sync helion-train --config "${CONFIG_PATH}" "$@"
