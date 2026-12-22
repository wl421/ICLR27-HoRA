#!/bin/bash
set -x


export SHARP_COLL_ENABLE_SAT=0

export NCCL_ASYNC_ERROR_HANDLING=1

export CUDA_LAUNCH_BLOCKING=0
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:2048


export ACCELERATE_BACKEND=nccl
export NCCL_TIMEOUT_MINS=30

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_NVLS_ENABLE=0

export PYTHONPATH="${PYTHONPATH}:$(pwd)"


# ===== LLM Selection: set to "llama" or "qwen" =====
LLM_NAME=llama

BASE_RUN_NAME=${LLM_NAME}_VT


OUTPUT_DIR=./checkpoints/${BASE_RUN_NAME}

torchrun --nproc_per_node=8 \
    --nnodes=1 \
    --node_rank="0" \
    --master_addr="localhost" \
    --master_port=6670 \
    train/train.py \
    --llm_name $LLM_NAME \
    --output_dir ${OUTPUT_DIR} \
    --bf16 True \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --eval_strategy "no" \
    --save_only_model True \
    --save_strategy "steps" \
    --save_steps 0.5 \
    --save_total_limit 2 \
    --learning_rate 1e-4 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 5 \
    --do_train True \
    --deepspeed "zero_stage2_config.json" \
    --report_to wandb \
    --run_name $BASE_RUN_NAME \
    --remove_unused_columns False \
    --tf32 True \
    --dataloader_num_workers 4 \
    --use_hashed_lora_a \
    --hash_compression_image 0.6 \
    --hash_use_xi_image True \
    --hash_seed_image 2 \
    --hash_compression_text 0.5 \
    --hash_use_xi_text True \
    --hash_seed_text 5
