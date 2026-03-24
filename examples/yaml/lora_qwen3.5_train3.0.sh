PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
MAX_PIXELS=1048576 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model /root/autodl-tmp/model/Qwen3.5-27B \
    --tuner_type lora \
    --lora_rank 512 \
    --lora_alpha 512 \
    --lora_dropout 0.05 \
    --target_modules all-linear \
    --dataset binary_train3.0_1000 \
    --load_from_cache_file true \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --split_dataset_ratio 0 \
    --torch_dtype bfloat16 \
    --num_train_epochs 15 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 2 \
    --learning_rate 1e-4 \
    --gradient_accumulation_steps 1 \
    --group_by_length true \
    --output_dir /root/autodl-tmp/output/lora_output/qwen3.5_27b_train3.0_15epochs_lora_r512_a512 \
    --eval_steps 400 \
    --save_steps 200 \
    --save_total_limit 10 \
    --logging_steps 5 \
    --max_length 8196 \
    --warmup_ratio 0.01 \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --save_on_each_node true \
    --deepspeed zero3  