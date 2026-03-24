#!/bin/bash
# =============================================================================
# GRPO + LoRA + DeepSpeed 训练
# - 数据集: train3.0_grpo.jsonl（需为 messages + images + solution 格式；
#   已在 ms-swift dataset_info 中注册该路径，直接 --dataset 此路径即可）
# - 模型: Qwen3.5-9B
# - 奖励函数: binary_cls（良性/恶性二分类）
# =============================================================================
# PYTHON_EXEC=/root/autodl-tmp/miniconda3/envs/swift/bin/python
# 多模态 VL 时取消下一行注释并调整数值；纯文本模型请注释掉
# export MAX_PIXELS= 1048576
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TORCHINDUCTOR_CACHE_DIR="/root/autodl-tmp/torch_cache"
export TRITON_CACHE_DIR="/root/autodl-tmp/torch_cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# 单机多卡：按实际卡数修改 CUDA_VISIBLE_DEVICES 与 NPROC_PER_NODE
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export NPROC_PER_NODE=6
export MAX_PIXELS=50176



swift rlhf \
    --rlhf_type grpo \
    --model /root/autodl-tmp/model_zools/qwen3.5-9b \
    --dataset /root/autodl-tmp/binary/train4.0_grpo.jsonl \
    --reward_funcs breast_grpo \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --target_modules all-linear \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.5 \
    --vllm_tensor_parallel_size 2 \
    --torch_dtype bfloat16 \
    --deepspeed zero3 \
    --num_train_epochs 1 \
    --max_completion_length 512 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.05 \
    --save_steps 200 \
    --save_total_limit 3 \
    --report_to tensorboard \
    --logging_steps 5 \
    --split_dataset_ratio 0 \
    --dataloader_num_workers 8 \
    --dataset_num_proc 4 \
    --num_generations 4 \
    --temperature 1.0 \
    --top_p 0.9 \
    --output_dir /root/autodl-tmp/output/grpo_output \
    --load_from_cache_file true

# 可选：使用 vLLM 加速 rollout（需额外 GPU 或与训练共享）
# 取消下面注释并注释掉上面不含 use_vllm 的 swift rlhf 块，或合并到同一命令中：
#    --use_vllm true \
#    --vllm_mode colocate \
#    --vllm_gpu_memory_utilization 0.5 \
#    --vllm_tensor_parallel_size 2 \
#    --sleep_level 1 \
