PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
NPROC_PER_NODE=8 \
MAX_PIXELS=1048576 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
swift sft \
    --model /root/autodl-tmp/output/SFT_output/qwen3.5_27b_5epochs_0eval/v5-20260313-082932/checkpoint-3600 \
    --tuner_type full \
    --dataset 'binary_train3.0_single' \
    --load_from_cache_file true \
    --add_non_thinking_prefix true \
    --loss_scale ignore_empty_think \
    --split_dataset_ratio 0 \
    --torch_dtype bfloat16 \
    --num_train_epochs 4 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --learning_rate 1e-5 \
    --gradient_accumulation_steps 1 \
    --group_by_length true \
    --output_dir /root/autodl-tmp/output/SFT_output/qwen3.5_27b_checkpoint_3600_4epochs_single \
    --eval_steps 400 \
    --save_steps 200 \
    --save_total_limit 8 \
    --logging_steps 5 \
    --max_length 8196 \
    --warmup_ratio 0.05 \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --save_on_each_node true \
    --save_only_model true \
    --deepspeed zero3  