# Helion CUDA training image with matching nvcc + PyTorch cu124 + FlashAttention-2.
#
# Build:
#   docker build -t helion-cuda:cu124 .
# Optional Hopper/Blackwell build (adds FlashAttention-4):
#   docker build --build-arg INSTALL_FA4=1 -t helion-cuda:cu124-fa4 .
#
# Run training (mounting local source, configs, caches, and outputs for live updates):
#   docker run --rm --gpus all --ipc=host \
#     -v "$(pwd)/src:/app/src" \
#     -v "$(pwd)/configs:/app/configs" \
#     -v "$(pwd)/data:/app/data" \
#     -v "$(pwd)/outputs:/app/outputs" \
#     helion-cuda:cu124 \
#     helion-train --config configs/training/pretrain/nano.yaml

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
ARG INSTALL_FA2=1
ARG INSTALL_FA4=0
ARG MAX_JOBS=4

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:/root/.local/bin:${PATH}" \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# System build essentials for FlashAttention CUDA extension compilation.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        ninja-build \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install uv from the official Astral image.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Create a Python 3.12 virtual environment managed by uv.
RUN uv venv --python "${PYTHON_VERSION}" /app/.venv
ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

# Install matching PyTorch 2.6.0 cu124 wheels (matches nvidia/cuda:12.4.1 nvcc).
RUN uv pip install \
        --index-url https://download.pytorch.org/whl/cu124 \
        "torch==2.6.0" \
    && uv pip install packaging wheel setuptools einops ninja

# Copy package metadata and source, then install Helion editable so bind mounts reflect live edits.
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN uv pip install --no-deps -e . && uv pip install \
        "pydantic>=2.0" \
        "pyyaml>=6.0" \
        "loguru>=0.7" \
        "tokenizers>=0.20,<1.0" \
        "datasets>=3.0" \
        "huggingface_hub>=0.25" \
        "tensorboard>=2.17" \
        "numpy>=1.26" \
        "matplotlib>=3.8" \
        "nvidia-ml-py>=12.0" \
        "google-colab-cli>=0.8"

# Optionally install FlashAttention-2 matching PyTorch 2.6.0 cu124 cxx11abiFALSE cp312.
ARG FA2_WHEEL_URL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
RUN if [ "${INSTALL_FA2}" = "1" ]; then \
        uv pip install --no-deps "${FA2_WHEEL_URL}" \
        && python -c "import torch, flash_attn; from flash_attn import flash_attn_func; print('FA2 OK:', torch.__version__, flash_attn.__version__, 'ABI:', torch._C._GLIBCXX_USE_CXX11_ABI)"; \
    fi

# Optionally install FlashAttention-4 (Hopper/Blackwell SM90+ only).
RUN if [ "${INSTALL_FA4}" = "1" ]; then \
        uv pip install --no-build-isolation "flash-attn-4>=4.0.0b1"; \
    fi

# Smart runtime entrypoint: auto-installs FA4 on Hopper/Blackwell (SM90+) GPUs if missing.
ENV AUTO_INSTALL_FA4=1
COPY docker/entrypoint.sh /usr/local/bin/helion-entrypoint.sh
RUN chmod +x /usr/local/bin/helion-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/helion-entrypoint.sh"]

CMD ["helion-train", "--config", "configs/training/pretrain/nano.yaml"]
