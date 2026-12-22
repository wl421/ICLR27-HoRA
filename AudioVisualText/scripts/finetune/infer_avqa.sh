#!/bin/bash

# Environment Variables
WORLD_SIZE=1
NPROC_PER_NODE=2
MASTER_PORT=6668
RANK=0

# ===== LLM Selection: set to "llama" or "qwen" =====
LLM_NAME=llama
llama_ckpt_path=weight/Llama-2-7b-chat-hf
qwen_ckpt_path=weight/Qwen2-7B-Instruct
if [ "$LLM_NAME" = "qwen" ]; then
    MODEL_PATH=$qwen_ckpt_path
else
    MODEL_PATH=$llama_ckpt_path
fi

# Disable GPU P2P and InfiniBand communication.
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"

# Training Arguments
LOCAL_BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=4
GLOBAL_BATCH_SIZE=$WORLD_SIZE*$NPROC_PER_NODE*$LOCAL_BATCH_SIZE*$GRADIENT_ACCUMULATION_STEPS
# 16*8*4
# Log Arguments
export TRANSFORMERS_OFFLINE=1
export WANDB_PROJECT=finetune


RUN_NAME=test
OUTP_DIR=results
export TOKENIZERS_PARALLELISM='true'
export ASCEND_LAUNCH_BLOCKING='1'

torchrun --nproc_per_node $NPROC_PER_NODE \
    --master_port $MASTER_PORT \
    scripts/finetune/inference_cut.py \
    --llm_name $LLM_NAME \
    --reserved_modality None \
    --loramethod test \
    --model_name_or_path $MODEL_PATH \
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
    --ckpt_dir "ckpt" \
    --avqa_task True \
    --ave_task False \
    --visual_branch True \
    --video_frame_nums 10 \
    --vit_ckpt_path weight/visual_encoder/clip-vit-large-patch14 \
    --image_size 224 \
    --patch_size 14 \
    --visual_query_token_nums 32 \
    --audio_branch True \
    --BEATs_ckpt_path weight/audio_encoder/beats_iter3_plus/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt \
    --audio_query_token_nums 32 \
    --output_dir 'not_used' \
    --batch_size 4 \
    --inference_output_dir "dir"