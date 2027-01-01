#!/usr/bin/env bash
# Launch Helion 7B Dense ELR Looped + Variant D (elr_looped_moe) online GRPO/RLVR
# on a single A100 80GB (SM80) GPU in native BF16 with automatic HF checkpoint pull.
# Set SKIP_DEPS=1 to skip uv sync and optional dependency checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="configs/training/grpo/helion_7b_mtp_elr_looped_moe_a100_bf16_grpo.yaml"
SFT_CKPT_DIR="outputs/runs/sft/helion_7b_mtp_elr_looped_moe_a100_bf16_sft"
SFT_CKPT_PATH="${SFT_CKPT_DIR}/latest.pt"

log() {
  printf '[helion-a100-7b-grpo] %s\n' "$*"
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
# Prevent subsequent `uv run` calls from pruning uv-pip-installed FA2.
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
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ ! -f "${SFT_CKPT_PATH}" ]]; then
  log "Local SFT checkpoint missing at ${SFT_CKPT_PATH}; attempting public HF pull..."
  uv run --no-sync python -c "
from pathlib import Path
from helion.training.checkpointing.hf_checkpoint_puller import HfCheckpointPuller
from helion.training.engine.hf_sync_config import HfSyncConfig

out_dir = Path('${SFT_CKPT_DIR}')
sft_cfg = HfSyncConfig(
    repo_id='basaanithanaveenkumar/helion',
    private=False,
    path_in_repo='helion_7b_mtp_elr_looped_moe_a100_bf16_sft',
)
pulled = HfCheckpointPuller(out_dir, sft_cfg).pull_latest()
if pulled is None:
    print('SFT checkpoint not found on HF; falling back to Stage 2 pretrain checkpoint...')
    stage2_cfg = HfSyncConfig(
        repo_id='basaanithanaveenkumar/helion',
        private=False,
        path_in_repo='helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe',
    )
    pulled = HfCheckpointPuller(out_dir, stage2_cfg).pull_latest()
if pulled is None:
    raise SystemExit('ERROR: Could not pull SFT or Stage 2 checkpoint from Hugging Face.')
print(f'Ready: {pulled}')
"
fi

log "Init checkpoint:             ${SFT_CKPT_PATH}"
log "GRPO output dir:             outputs/runs/grpo/helion_7b_mtp_elr_looped_moe_a100_bf16_grpo"
log "Launching Helion 7B A100 BF16 GRPO: ${CONFIG_PATH}"
exec uv run --no-sync helion-grpo --config "${CONFIG_PATH}" "$@"
