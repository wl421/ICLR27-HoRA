#!/bin/bash

# Environment Variables
WORLD_SIZE=1
NPROC_PER_NODE=4
MASTER_PORT=6667
RANK=0

export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"


# ===== LLM Selection: set to "llama" or "qwen" =====
LLM_NAME=llama
llama_ckpt_path=weight/Llama-2-7b-chat-hf
qwen_ckpt_path=weight/Qwen2-7B-Instruct
if [ "$LLM_NAME" = "qwen" ]; then
    MODEL_PATH=$qwen_ckpt_path
else
    MODEL_PATH=$llama_ckpt_path
fi

# Training Arguments
LOCAL_BATCH_SIZE=2
GRADIENT_ACCUMULATION_STEPS=1
export TRANSFORMERS_OFFLINE=1

RUN_NAME=${LLM_NAME}_ave_l1
export WANDB_PROJECT=finetune
OUTP_DIR=results
export TOKENIZERS_PARALLELISM='true'
export ASCEND_LAUNCH_BLOCKING='1'
torchrun --nproc_per_node $NPROC_PER_NODE \
    --master_port $MASTER_PORT \
    scripts/finetune/finetune.py \
    --deepspeed deepspeed/stage2-offload.json \
    --llm_name $LLM_NAME \
    --reserved_modality None \
    --loramethod train \
    --model_name_or_path $MODEL_PATH \
    --exp_desc "moka_l1" \
    --freeze_backbone True \
    --lora_enable True \
    --bits 32 \
    --lora_r 444 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --blc_weight 1 \
    --blc_alpha 1 \
    --bf16 True \
    --tf32 False \
    --fp16 False \
    --avqa_task False \
    --ave_task True \
    --save_modules vl_projector,al_projector,lora \
    --visual_branch True \
    --video_frame_nums 10 \
    --vit_ckpt_path weight/visual_encoder/clip-vit-large-patch14 \
    --select_feature patch \
    --image_size 224 \
    --patch_size 14 \
    --visual_query_token_nums 32 \
    --audio_branch True \
    --BEATs_ckpt_path weight/audio_encoder/beats_iter3_plus/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
    --audio_query_token_nums 32 \
    --output_dir $OUTP_DIR/$WANDB_PROJECT/$RUN_NAME \
    --num_train_epochs 3 \
    --per_device_train_batch_size $LOCAL_BATCH_SIZE \
    --per_device_eval_batch_size $LOCAL_BATCH_SIZE \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --ddp_find_unused_parameters True \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 0.1 \
    --save_total_limit 10 \
    --learning_rate 1e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --gradient_checkpointing True \
    --half_precision_backend "auto" \
    --dataloader_num_workers 4 \
    --report_to wandb \
    --run_name $RUN_NAME \
    --l1_lambda 1e-4
