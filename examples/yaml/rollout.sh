export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TORCHINDUCTOR_CACHE_DIR="/root/autodl-tmp/torch_cache"
export TRITON_CACHE_DIR="/root/autodl-tmp/torch_cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# 单机多卡：按实际卡数修改 CUDA_VISIBLE_DEVICES 与 NPROC_PER_NODE
export CUDA_VISIBLE_DEVICES=4,5
swift rollout \
    --model /root/autodl-tmp/model_zools/qwen3.5-9b \
    --vllm_tensor_parallel_size 2 \
    --vllm_gpu_memory_utilization 0.6