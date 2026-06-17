#!/usr/bin/env bash
# =============================================================================
# StarVLA environment setup using uv (replaces the conda flow in docs).
#
# Usage:
#   bash setup_env_uv.sh              # full install (torch + deps + flash-attn + editable)
#   SKIP_FLASH_ATTN=1 bash setup_env_uv.sh   # skip flash-attn (use attn_implementation=sdpa)
#
# Activate afterwards with:  source .venv/bin/activate
# =============================================================================
set -euo pipefail

# uv cache and project may live on different filesystems (e.g. lustre) where
# hardlinking is unsupported; copy instead of failing/warning.
export UV_LINK_MODE=copy

PYTHON_VERSION="3.10"
# torch wheel index. cu126 matches this machine's CUDA 12.6 toolkit (nvcc).
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
TORCH_VERSION="2.6.0"
TORCHVISION_VERSION="0.21.0"          # pairs with torch 2.6.0 (pinned in requirements.txt)
FLASH_ATTN_VERSION="2.7.4.post1"      # verified working with nvcc 12.x

cd "$(dirname "$0")"

echo "==> [1/5] Creating virtualenv (.venv) with Python ${PYTHON_VERSION}"
uv venv --python "${PYTHON_VERSION}" .venv

echo "==> [2/5] Installing torch ${TORCH_VERSION} + torchvision ${TORCHVISION_VERSION} (cu126)"
uv pip install --python .venv \
  "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
  --index-url "${TORCH_INDEX_URL}"

echo "==> [3/5] Installing project requirements"
uv pip install --python .venv -r requirements.txt

if [[ "${SKIP_FLASH_ATTN:-0}" != "1" ]]; then
  echo "==> [4/5] Installing flash-attn ${FLASH_ATTN_VERSION} (--no-build-isolation)"
  # flash-attn builds against the already-installed torch + system nvcc.
  uv pip install --python .venv \
    "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation
else
  echo "==> [4/5] SKIPPING flash-attn (SKIP_FLASH_ATTN=1) — use attn_implementation=sdpa"
fi

echo "==> [5/5] Installing starVLA (editable)"
uv pip install --python .venv -e . --no-build-isolation

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Smoke test:           python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'"
