#!/usr/bin/env bash
# Launch Helion 7B Dense ELR Looped + Variant D (elr_looped_moe) FP8 Stage 2 continued
# training on a single RTX PRO 6000 Blackwell (96 GB, SM120) GPU with automatic dependency
# setup and full MTP HF auto-resume.
# Set SKIP_DEPS=1 to skip uv sync and optional dependency checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml"

log() {
  printf '[helion-fp8-7b-looped-mtp-elr-moe] %s\n' "$*"
}

cd "${REPO_ROOT}"
export PATH="${HOME}/.local/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
  log "ERROR: 'uv' is not installed. Run scripts/setup.sh or install uv first." >&2
  exit 1
fi

HAS_LOCAL_OVERRIDE=0
for arg in "$@"; do
  case "${arg}" in
    --init-from|--init-from=*|--resume|--resume=*)
      HAS_LOCAL_OVERRIDE=1
      ;;
  esac
done

if [[ -z "${HF_TOKEN:-}" && "${HAS_LOCAL_OVERRIDE}" -eq 0 ]]; then
  log "WARNING: HF_TOKEN is unset; private repo 'basaanithanaveenkumar/helion' pull/push may fail unless --init-from or --resume is supplied." >&2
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
            (uv pip install packaging wheel setuptools ninja && uv pip install --no-build-isolation "flash-attn-4>=4.0.0b1") || log "WARNING: FA4 install failed; falling back to PyTorch SDPA."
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

# Verify required FP8 runtime imports (and soft-check MXFP8 availability) before launching training.
uv run --no-sync python -c "
import torch, torchao
from torchao.float8 import Float8LinearConfig
try:
    from torchao.prototype.mx_formats import MXLinearConfig
    mx_status = 'available'
except Exception as exc:
    mx_status = f'unavailable ({exc}; will fall back to dynamic rowwise FP8)'
print('Runtime OK:', torch.__version__, 'CUDA:', torch.version.cuda, 'torchao:', torchao.__version__, 'MXLinearConfig:', mx_status)
"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
log "Full MTP HF checkpoint:      basaanithanaveenkumar/helion/helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe/latest.pt (auto-resume)"
log "Stage 2 HF target folder:    basaanithanaveenkumar/helion/helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe"
log "Warmup: new_param_warmup_steps=0 (immediate full all-layer training across trunk + MTP)"
log "Prediction: next-5-token (t+1 via lm_head + t+2..t+5 via elr_looped_moe, k=[2,3,4,5])"
log "Loops: mixed [1] + [2,4,6,8] with dynamic-k CE weighting enabled"
log "Launching Helion 7B Stage 2 FP8 training: ${CONFIG_PATH}"
exec uv run --no-sync helion-train --config "${CONFIG_PATH}" "$@"
