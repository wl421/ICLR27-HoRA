
# ===== LLM Selection: set to "llama" or "qwen" =====
LLM_NAME=llama

torchrun --nproc_per_node=8 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr="localhost" \
  --master_port=29505 \
  mmbench.py \
  --llm_name $LLM_NAME \
  --model_path "ckpt" \
  --name_tag "final_test" \
  --deepspeed "../../zero_stage2_config.json" \
  --report_to wandb \
  --run_name eval_run \
  --remove_unused_columns False