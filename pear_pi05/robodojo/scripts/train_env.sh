# Source from the staged directory before local-only, single-host JAX training.
unset all_proxy ALL_PROXY http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ROBODOJO_ASSET_PROXY
source env_pi.sh
export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_NET_PLUGIN=none NCCL_SOCKET_IFNAME=lo NCCL_SHM_DISABLE=0
export CUDA_VISIBLE_DEVICES="${ASYNC_TRAIN_DEVICES:-0,1,4,5}"
