python /root/ms-swift-main/evaluation/eval.py \
  --model /root/autodl-tmp/output/SFT_output/qwen3.5_27b_5epochs_0eval/v5-20260313-082932/checkpoint-3600 \
  --adapter_dir /root/autodl-tmp/output/lora_output/qwen3.5_27b_20epochs_lora_r256_a256/v1-20260313-173241/checkpoint-2400 \
  --data_path /root/autodl-tmp/binary/val4.1_536.json \
  --data_type json \
  --image_root /root/autodl-tmp/binary \
  --data_path2 /root/autodl-tmp/yxh/benchmark_qa_21_cn_s/processed/test-00000-of-00001.parquet \
  --data_type2 parquet \
  --output_file /root/ms-swift-main/evaluation/eval_output/qwen3.5_27b_20epochs_lora_2400steps_swift_eval_combined.json \
  --max_new_tokens 512