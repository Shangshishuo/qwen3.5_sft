python /root/ms-swift-main/evaluation/eval.py \
  --model /root/autodl-tmp/output/SFT_output/qwen3.5_27b_checkpoint_252_4epochs/v0-20260315-195652/checkpoint-200 \
  --data_path /root/autodl-tmp/binary/val3.0_plus50_baogao.json \
  --data_type json \
  --image_root /root/autodl-tmp/binary \
  --output_file /root/ms-swift-main/evaluation/eval_output/baogao/qwen3.5_27b_checkpoint_252_4epochs_200steps_eval_baogao.json \
  --max_new_tokens 512