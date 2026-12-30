#!/usr/bin/env bash
# Launch Helion 7B Dense ELR Looped (k=1..8, 56L Option C) FP8 pretraining on a single
# RTX PRO 6000 Blackwell (96 GB, SM120) GPU with automatic dependency setup.
# Set SKIP_DEPS=1 to skip uv sync and optional dependency checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml"

log() {
  printf '[helion-fp8-7b-looped] %s\n' "$*"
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
# Prevent subsequent `uv run` calls from pruning uv-pip-installed torchao/FA4/CCE.
export UV_NO_SYNC=1

if [[ "${SKIP_DEPS:-0}" != "1" ]]; then
  if ! uv run --no-sync python -c "import torchao" >/dev/null 2>&1; then
    log "Installing torchao (required for torch_titan_fp8)..."
    uv pip install --no-cache torchao
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    MAJOR_CAP="${COMPUTE_CAP%%.*}"
    CUDA_MAJOR="$(uv run --no-sync python -c 'import torch; print((torch.version.cuda or "12").split(".")[0])' 2>/dev/null || echo 12)"
    log "Detected GPU SM${COMPUTE_CAP:-unknown} (CUDA ${CUDA_MAJOR})"
    case "${MAJOR_CAP}" in
      9|10|12)
        if ! uv run --no-sync python -c "from flash_attn.cute import flash_attn_func" >/dev/null 2>&1; then
          if [[ "${CUDA_MAJOR}" -ge 13 ]]; then
            log "Installing flash-attn-4[cu13]..."
            uv pip install --no-cache "flash-attn-4[cu13]" || log "WARNING: FA4 install failed; falling back to PyTorch SDPA."
          else
            log "Installing flash-attn-4>=4.0.0b1..."
            uv pip install --no-build-isolation "flash-attn-4>=4.0.0b1" || log "WARNING: FA4 install failed; falling back to PyTorch SDPA."
          fi
        fi
        ;;
      8)
        if ! uv run --no-sync python -c "from flash_attn import flash_attn_func" >/dev/null 2>&1; then
          log "Installing flash-attn>=2.7 (SM8x)..."
          (uv pip install packaging wheel setuptools ninja && uv pip install --no-build-isolation "flash-attn>=2.7") || log "WARNING: FA2 install failed; falling back to PyTorch SDPA."
        fi
        ;;
      *)
        log "Skipping FlashAttention install for SM${COMPUTE_CAP:-unknown}; PyTorch SDPA will be used."
        ;;
    esac
  else
    log "WARNING: nvidia-smi not found; skipping FlashAttention install."
  fi

  if ! uv run --no-sync python -c "import cut_cross_entropy" >/dev/null 2>&1; then
    log "Installing optional cut-cross-entropy for fused linear CE (falls back to chunked CE if unavailable)..."
    uv pip install --no-cache "cut-cross-entropy" || log "WARNING: cut-cross-entropy install failed; built-in chunked CE will be used."
  fi
fi

# Verify required FP8 runtime imports before launching training.
uv run --no-sync python -c "import torch, torchao; from torchao.float8 import Float8LinearConfig; print('Runtime OK:', torch.__version__, 'CUDA:', torch.version.cuda, 'torchao:', torchao.__version__)"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
log "Launching Helion 7B Dense ELR Looped FP8 training: ${CONFIG_PATH}"
exec uv run --no-sync helion-train --config "${CONFIG_PATH}" "$@"
