#!/usr/bin/env bash
ASYNC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASYNC_WORKSPACE="${ASYNC_WORKSPACE:-$(cd "$ASYNC_ROOT/../../.." && pwd)}"
export ASYNC_ROOT ASYNC_WORKSPACE
mkdir -p "$ASYNC_ROOT/work_dirs"
source "$ASYNC_ROOT/.venv/bin/activate"
export OPENPI_ROOT="$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/repos/openpi"
export LIBERO_ROOT="$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/repos/LIBERO-master"
export PYTHONPATH="$ASYNC_ROOT:$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$LIBERO_ROOT"
export LIBERO_CONFIG_PATH="$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/config/libero"
export DEBUG_MODE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XLA_FLAGS="--xla_gpu_force_compilation_parallelism=4"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export __EGL_VENDOR_LIBRARY_FILENAMES="$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/config/nvidia_egl.json"
export OPENPI_DATA_HOME="$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/cache/openpi"
ASYNC_COMPILER_TMP="/tmp/asyncrl-compiler-$UID"
mkdir -p "$ASYNC_COMPILER_TMP"
if [ ! -e "$ASYNC_ROOT/work_dirs/compiler_tmp" ]; then
    ln -s "$ASYNC_COMPILER_TMP" "$ASYNC_ROOT/work_dirs/compiler_tmp"
fi
export TMPDIR="$ASYNC_ROOT/work_dirs/compiler_tmp"
export JAX_COMPILATION_CACHE_DIR="$ASYNC_ROOT/work_dirs/jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
mkdir -p "$TMPDIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
