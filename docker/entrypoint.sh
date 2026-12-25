#!/usr/bin/env bash
set -euo pipefail

# Automatically install FlashAttention-4 on Hopper/Blackwell GPUs (SM90+) at startup.
if [ "${AUTO_INSTALL_FA4:-1}" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  cc="$(python -c 'import torch; print(f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}")' 2>/dev/null || true)"
  major="${cc%%.*}"
  if [ -n "${major}" ] && [ "${major}" -ge 9 ]; then
    if ! python -c "from flash_attn.cute import flash_attn_func" >/dev/null 2>&1; then
      cuda_major="$(python -c 'import torch; print((torch.version.cuda or "12").split(".")[0])' 2>/dev/null || echo 12)"
      pkg="flash-attn-4"
      if [ "${cuda_major}" -ge 13 ]; then
        pkg="flash-attn-4[cu13]"
      fi
      echo "[helion-entrypoint] Detected SM${cc} GPU (CUDA ${cuda_major}); installing ${pkg}..."
      uv pip install --no-cache "${pkg}" || echo "[helion-entrypoint] Warning: ${pkg} install failed; continuing with existing backend."
    fi
  fi
fi

exec "$@"
