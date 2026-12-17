#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p .envs
case "${1:-}" in
    vlm)
        uv venv --allow-existing --python 3.11 .envs/vlm
        uv pip install --python .envs/vlm/bin/python 'torch>=2.7' torchvision 'transformers>=5.6,<6' \
            accelerate pillow scipy qwen-vl-utils sentencepiece safetensors h5py
        ;;
    pi05)
        UV_PROJECT_ENVIRONMENT="$ROOT/.envs/pi05" GIT_LFS_SKIP_SMUDGE=1 \
            uv sync --project "$ROOT/third_party/openpi" --python 3.11 --no-dev --frozen
        cp -R third_party/openpi/src/openpi/models_pytorch/transformers_replace/. \
            .envs/pi05/lib/python3.11/site-packages/transformers/
        ;;
    libero)
        uv venv --allow-existing --python 3.10 .envs/libero
        uv pip install --python .envs/libero/bin/python --torch-backend cpu \
            'numpy==1.26.4' 'mujoco==3.2.3' 'robosuite==1.4.0' 'gym==0.26.2' 'bddl==1.0.1' \
            'opencv-python==4.11.0.86' 'scipy==1.15.3' 'setuptools<81' h5py huggingface-hub \
            './third_party/fast_rua[libero_plus]'
        ;;
    *) echo "Usage: bash tools/setup.sh {vlm|pi05|libero}" >&2; exit 2 ;;
esac
