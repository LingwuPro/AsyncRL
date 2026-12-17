#!/usr/bin/env bash
ASYNC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ASYNC_ROOT
source "$ASYNC_ROOT/.venv/bin/activate"
export PYTHONPATH="$ASYNC_ROOT:$ASYNC_ROOT/deps/openpi/src:$ASYNC_ROOT/deps/openpi-client/src:$ASYNC_ROOT/deps/LIBERO"
export LIBERO_CONFIG_PATH="$ASYNC_ROOT/assets/libero_config"
export OPENPI_DATA_HOME="$ASYNC_ROOT/assets/openpi_cache"
export ASYNC_BASE_CHECKPOINT="$ASYNC_ROOT/assets/pi05_libero"
export DEBUG_MODE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XLA_FLAGS="--xla_gpu_force_compilation_parallelism=4 --xla_gpu_enable_triton_gemm=false"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export __EGL_VENDOR_LIBRARY_FILENAMES="$ASYNC_ROOT/assets/graphics/nvidia_egl.json"
export LD_LIBRARY_PATH="$ASYNC_ROOT/assets/graphics:${LD_LIBRARY_PATH:-}"
export TMPDIR="/tmp/asyncrl-compiler-$UID"
export JAX_COMPILATION_CACHE_DIR="$ASYNC_ROOT/work_dirs/jax_cache_no_triton"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
