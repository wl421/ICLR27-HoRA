import torch.nn.functional as F
from torch import nn
import os
import os
import socket
import subprocess
from datetime import timedelta
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils.logging import (enable_default_handler,
                                        enable_explicit_format, set_verbosity)
import torch
import torch.multiprocessing as mp
from torch import distributed as dist
from transformers import (HfArgumentParser, TrainingArguments,
                          set_seed)


import sys
import logging
import argparse
from dataclasses import dataclass, field
import ast
import torch
from transformers import Trainer
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import pickle
from pycocotools import mask as maskUtils
import warnings
from tqdm import tqdm
import deepspeed
import cv2
from dist_utils import init_dist
import json

from collections import OrderedDict

from modified_peft import LoraConfig
from modified_peft import PeftMixedModel
from modified_peft.tuners.lora.hashed_layer import HashedLinear

from transformers import CLIPImageProcessor
from modified_models.modelling_llava import LlavaForConditionalGeneration
from datasets import load_from_disk, concatenate_datasets
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from modified_models.configuration_llava import LlavaConfig
import transformers


warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

os.environ['TOKENIZERS_PARALLELISM'] = 'true'


class TrainDataset(Dataset):
    def __init__(self, config,image_processor,tokenizer):
        self.config = config
        self.llm_name = config.llm_name
        self.image_processor = image_processor
        self.tokenizer = tokenizer


        json_path='dataset/VisualText/llava_instruct_150k_aokvqa12k.json'

        with open(json_path,'r') as f:
            samples = json.load(f)
        
        image_root_path='dataset/VisualText/train2017'
        
        self.samples=[]
        for i,sample in enumerate(samples):
            image_path=os.path.join(image_root_path,sample['image'])
            conversation=sample['conversations']
            
            # make sinlge-turn conversation
            for j in range(0, len(conversation), 2):  
                if j+1 < len(conversation):  
                    human_turn = conversation[j]
                    gpt_turn = conversation[j+1]
                    
                    
                    if human_turn['from'] == 'human' and gpt_turn['from'] == 'gpt':
                        
                        human_value = human_turn['value'].replace('<image>', '').strip()
                        
                        human_value = 'This is an image:\n<image_start><image><image_end>\nPlease answer this question: ' + human_value
                        
                        
                        single_turn_conversation = [
                            {'from': 'human', 'value': human_value},
                            {'from': 'gpt', 'value': gpt_turn['value']}
                        ]
                        
                        self.samples.append({
                            'image': image_path,
                            'conversation': single_turn_conversation,
                        })
    
    def __len__(self):
        return len(self.samples)
    


    def tokenizer_target(self,input_ids, return_tensors=None):

        if '<|im_end|>' in self.tokenizer.get_vocab():
            inst_end_ids = self.tokenizer.encode('<|im_start|>assistant\n', add_special_tokens=False)
            eos_ids = self.tokenizer.encode('<|im_end|>', add_special_tokens=False)
        else:
            inst_end_ids = self.tokenizer.encode('[/INST]', add_special_tokens=False)
            eos_ids = self.tokenizer.encode('</s>', add_special_tokens=False)
        
        def matches_token_sequence(input_list, start_pos, token_sequence):
            if start_pos + len(token_sequence) > len(input_list):
                return False
            return input_list[start_pos:start_pos + len(token_sequence)] == token_sequence
        
        if isinstance(input_ids, list):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        
        
        target_ids = torch.full_like(input_ids.squeeze(), -100, dtype=input_ids.dtype, device=input_ids.device)
        input_ids_squeezed = input_ids.squeeze()
        input_ids_list = input_ids_squeezed.tolist()
        
        
        i = 0
        while i < len(input_ids_list):
            if matches_token_sequence(input_ids_list, i, inst_end_ids):
                start_idx = i + len(inst_end_ids)
                

                end_idx = -1
                for j in range(start_idx, len(input_ids_list) - len(eos_ids) + 1):
                    if matches_token_sequence(input_ids_list, j, eos_ids):
                        end_idx = j
                        break
                
                if end_idx != -1:
                    target_ids[start_idx:end_idx + len(eos_ids)] = input_ids_squeezed[start_idx:end_idx + len(eos_ids)]
                    
                    i = end_idx + len(eos_ids)
                else:
                    # i += 1
                    target_ids[start_idx:] = input_ids_squeezed[start_idx:]
                    break
            else:
                i += 1
        
        return target_ids


    
    def __getitem__(self, idx):

        image_path=self.samples[idx]['image']
        conversation=self.samples[idx]['conversation']

        image = Image.open(image_path).convert('RGB')
        image = image.resize((224,224))
        image = self.image_processor.preprocess([image],return_tensors='pt')
        
        
        pixel_values = image['pixel_values']
        if torch.isnan(pixel_values).any() or torch.isinf(pixel_values).any():
            raise ValueError(f"Invalid pixel values detected in image {image_path}")

        messages = [
                {"role": "system", "content": "You are a helpful assistant."},
            ]
        
        for turn in conversation:
            if turn['from'] == 'human':
                content = turn['value'].replace('<image>', '<image_pad>')
                messages.append({
                    "role": "user",
                    "content": content,
                })
            elif turn['from'] == 'gpt':
                messages.append({
                    "role": "assistant",
                    "content": turn['value'],
                })
        
        instruction = self.tokenizer.apply_chat_template(conversation=messages,tokenize=False)

        instruction = instruction.replace('<image_pad>', '<image>')



        inputs = instruction.replace('<image>', '<image>' * 32)


        if self.llm_name == 'qwen':
            MAX_SEQ_LEN = 620
        input_ids = self.tokenizer.encode(inputs, add_special_tokens=False,return_tensors='pt')
        if self.llm_name == 'qwen':
            if input_ids.shape[1] > MAX_SEQ_LEN:
                input_ids = input_ids[:, :MAX_SEQ_LEN]

        image_pad_id = self.tokenizer.convert_tokens_to_ids("<image>")

        my_image_mask = input_ids == image_pad_id
        my_text_mask= input_ids != image_pad_id

        if self.llm_name == 'llama':
            input_ids = torch.where(input_ids == image_pad_id, 0, input_ids)
        
        target_ids = self.tokenizer_target(input_ids, return_tensors="pt").unsqueeze(0)


        image_positions = torch.where(my_image_mask)[1] 
        if len(image_positions) > 0:

            last_image_token_pos = image_positions[-1]
            seq_len = my_image_mask.size(1)
            position_mask = torch.arange(seq_len, device=my_image_mask.device) > last_image_token_pos
            position_mask = position_mask.unsqueeze(0)  
        else:
            position_mask = torch.zeros_like(my_image_mask, dtype=torch.bool)
        
        question_mask = ~(my_image_mask) & (target_ids == -100) & position_mask





        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)

        inputs_kwargs={}
        inputs_kwargs['input_ids']=input_ids.squeeze(0)
        inputs_kwargs['labels']=target_ids.squeeze(0)
        inputs_kwargs['attention_mask']=attention_mask.squeeze(0)
        inputs_kwargs['position_ids']=position_ids.squeeze(0)
        inputs_kwargs['pixel_values']=pixel_values
        inputs_kwargs['my_image_mask']=my_image_mask.squeeze(0)
        inputs_kwargs['my_text_mask']=my_text_mask.squeeze(0)
        inputs_kwargs['question_mask']=question_mask.squeeze(0)



        return inputs_kwargs



@dataclass
class DataCollatorForTrainDataset(object):

    def __call__(self, features):


        batch = {}
        batch_size = len(features)

        max_len = max(len(feature['input_ids']) for feature in features)


        
        input_ids_pad=2
        target_ids_pad=-100
        attention_mask_pad=False
        position_ids_pad=1
        mask_pad=False

        for key in features[0].keys():
            if key == 'input_ids':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=input_ids_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'my_image_mask':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=mask_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'my_text_mask':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=mask_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'question_mask':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=mask_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'labels':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=target_ids_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'attention_mask':
                for i in range(batch_size):
                    padding_length = max_len - len(features[i][key])
                    features[i][key] = F.pad(features[i][key], (0, padding_length), value=attention_mask_pad).unsqueeze(0)
                batch[key] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            elif key == 'position_ids':
                
                max_position_ids = torch.arange(0, max_len, dtype=torch.long)
                
                batch[key] = max_position_ids.unsqueeze(0).expand(batch_size, -1).contiguous()
            elif key == 'pixel_values':
                batch['pixel_values'] = torch.cat([features[i][key] for i in range(batch_size)], dim=0)
            else:
                raise ValueError(f"Unsupported key: {key}")
            
        return batch


def init_tokenizer(tokenizer):
    added_tokens = []
    image_tokens = ['<image>','<image_start>','<image_end>']
    added_tokens += image_tokens
    video_tokens = ['<video>','<video_start>','<video_end>']
    added_tokens += video_tokens
    audio_tokens = ['<audio>','<audio_start>','<audio_end>']
    added_tokens += audio_tokens
    mask_tokens = ['<mask_start>','<mask_end>']
    added_tokens += mask_tokens
    num_new_tokens = tokenizer.add_tokens(added_tokens,special_tokens=True)

    mask_token_nums=6
    seg_tokens = [f'<mask_{i}>' for i in range(mask_token_nums)]
    num_new_tokens += tokenizer.add_tokens(seg_tokens,special_tokens=False)
    added_tokens += seg_tokens

    print(f'Added {num_new_tokens} tokens to LLaMA tokenizer: {added_tokens}')
    
    for token in added_tokens:
        print(f'Token ID: {tokenizer.convert_tokens_to_ids(token)}')
    


    return tokenizer


@dataclass
class ModelArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    model_path: str = field(
        default=None,
        metadata={'help': 'Path to the model checkpoint'}
    
    )
    attn_weight: float = field(default=0.05, metadata={"help": "Attn weight for LoRA"})
    llm_name: str = field(default='llama', metadata={"help": "LLM backbone: 'llama' or 'qwen'"})

    use_hashed_lora_a: bool = field(
        default=False,
        metadata={'help': 'Whether to use HashedNets for LoRA A matrix compression'}
    )

    hash_compression_image: float = field(
        default=0.5,
        metadata={'help': 'Compression ratio for image modality HashedNets (0~1)'}
    )
    hash_use_xi_image: bool = field(
        default=False,
        metadata={'help': 'Whether to use sign hashing (xi) for image modality'}
    )
    hash_seed_image: int = field(
        default=2,
        metadata={'help': 'Random seed for hash function for image modality'}
    )

    hash_compression_text: float = field(
        default=0.5,
        metadata={'help': 'Compression ratio for text modality HashedNets (0~1)'}
    )
    hash_use_xi_text: bool = field(
        default=False,
        metadata={'help': 'Whether to use sign hashing (xi) for text modality'}
    )
    hash_seed_text: int = field(
        default=5,
        metadata={'help': 'Random seed for hash function for text modality'}
    )



if __name__ == '__main__':

    parser = HfArgumentParser((ModelArguments, TrainingArguments))

    model_args, training_args = parser.parse_args_into_dataclasses()


    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        print("Logging is enabled")
        
        transformers.utils.logging.set_verbosity_info()


    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    set_verbosity(log_level)
    enable_default_handler()
    enable_explicit_format()


    
    logger.warning(
        f'Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}'
        + f'distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}'
    )
    logger.info(f'Training/evaluation parameters {training_args}')


    
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f'Output directory ({training_args.output_dir}) already exists and is not empty. '
                'Use --overwrite_output_dir to overcome.'
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f'Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change '
                'the `--output_dir` or add `--overwrite_output_dir` to train from scratch.'
            )
    
    set_seed(training_args.seed)

    print('########################################################')
    print('########################################################')




    llm_name = model_args.llm_name
    if llm_name == 'qwen':
        llm_path = 'weight/Qwen2-7B-Instruct'
        d_model = 3584
        visual_adapter_path = 'weight/qwen_vt/visual_pretrain.bin'
    else:
        llm_path = 'weight/Llama-2-7b-chat-hf'
        d_model = 4096
        visual_adapter_path = 'weight/llama/visual_pretrain.bin'

    vit_path = 'weight/visual_encoder/clip-vit-large-patch14'

    print(f'Loading {llm_name} config...')
    llm_config = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)

    print('Loading ViT config...')
    vision_config = AutoConfig.from_pretrained(vit_path, trust_remote_code=True)

    image_processor = CLIPImageProcessor.from_pretrained(vit_path, local_files_only=True)

    print(f'Loading tokenizer from {llm_name}...')
    if llm_name == 'qwen':
        tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True, use_fast=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True)

    print('tokenizer.vocab_size', tokenizer.vocab_size)
    print('llm_config.vocab_size', llm_config.vocab_size)
    print('len(tokenizer)', len(tokenizer))

    if llm_name == 'llama':
        tokenizer.chat_template = "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print('former tokenizer length', len(tokenizer))

    _len_before_init = len(tokenizer)
    tokenizer = init_tokenizer(tokenizer)
    _num_added_mm_tokens = len(tokenizer) - _len_before_init

    print('after tokenizer length', len(tokenizer),
          'num_added_mm_tokens=', _num_added_mm_tokens)
    print('tokenizer.vocab_size', tokenizer.vocab_size)
    print('llm_config.vocab_size', llm_config.vocab_size)

    image_size = 224
    patch_size = 14

    image_token_nums = (image_size // patch_size) * (image_size // patch_size)

    projector_config = {
        'hidden_size': 1024,
        'image_token_nums': image_token_nums,
        'd_model': d_model,
        'depth': 2,
        'image_token_nums': 256,
        'num_query_token': 32,
        'num_hidden_layers': 2,
        'bert_ckpt_path': 'weight/bert-base-uncased'
    }
    if llm_name == 'qwen':
        image_token_id = tokenizer.convert_tokens_to_ids("<image>")
        print(f'Creating LlavaConfig... (image_token_id={image_token_id})')
        llava_config = LlavaConfig(
            vision_config=vision_config,
            text_config=llm_config,
            image_token_id=image_token_id,
            vision_feature_layer=-2,
            vision_feature_select_strategy="default",
        )
    else:
        llava_config = LlavaConfig(
            vision_config=vision_config,
            text_config=llm_config,
            image_token_id=0,
            vision_feature_layer=-2,
            vision_feature_select_strategy="default",
        )

    print('Initializing LlavaForConditionalGeneration...')
    model = LlavaForConditionalGeneration(
        llava_config,
        projector_config=projector_config,
        llm_path=llm_path,
        llm_name=llm_name,
        vit_path=vit_path
    )

    model.resize_token_embeddings(len(tokenizer))
    print('resize token embeddings finished...')

    state_dict = torch.load(visual_adapter_path, map_location='cpu')
    embed_tokens_weight = state_dict.pop('model.embed_tokens.weight', None)

    if embed_tokens_weight is not None:
        if llm_name == 'llama':
            model.language_model.embed_tokens.load_state_dict({'weight': embed_tokens_weight}, strict=False)
            print('load embed_tokens_weight to model.language_model.embed_tokens.weight finished...')
        else:
            tgt_embed = model.language_model.embed_tokens.weight
            n_src, h_src = embed_tokens_weight.shape
            n_tgt, h_tgt = tgt_embed.shape
            if h_src != h_tgt:
                raise ValueError(
                    f'embed_tokens hidden dim mismatch: bin={h_src} vs model={h_tgt}.')
            if n_src == n_tgt:
                with torch.no_grad():
                    tgt_embed.data.copy_(embed_tokens_weight.to(dtype=tgt_embed.dtype,
                                                                device=tgt_embed.device))
                print(f'[embed load] full copy: {n_src} rows.')
            else:
                PRETRAIN_TRAILING_EXTRA = 2
                n_copy = max(min(n_src, n_tgt) - PRETRAIN_TRAILING_EXTRA, 0)
                with torch.no_grad():
                    tgt_embed.data[:n_copy].copy_(
                        embed_tokens_weight[:n_copy].to(dtype=tgt_embed.dtype,
                                                        device=tgt_embed.device)
                    )
                print(f'[embed load] partial copy: bin={n_src}, sft={n_tgt}, '
                    f'copied first {n_copy}; SFT-only rows [{n_copy}:{n_tgt}] kept mean-init.')

    new_state_dict = {}
    for key in state_dict.keys():
        if 'model.vl_projector.' in key:
            new_key = key.replace('model.vl_projector.', '')
            new_state_dict[new_key] = state_dict[key]

    model.model.multi_modal_projector.load_state_dict(new_state_dict, strict=False)
    print('load new_state_dict to model.model.multi_modal_projector finished...')

    
    for name, param in model.model.multi_modal_projector.named_parameters():
        param.data = param.data.to(torch.bfloat16)
    
    for name, param in model.lm_head.named_parameters():
        param.data = param.data.to(torch.bfloat16)

    print('Model initialization complete!')

    
    
    for name, param in model.named_parameters():
        if('model.multi_modal_projector' in name):
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    target_modules = []
    lora_trainable="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj"
    projs = lora_trainable.split(',')


    
    for name, param in model.named_modules():
        if('language_model' in name):
            for proj in projs:
                if(proj in name):
                    target_modules.append(name)
                    break


    r=4
    lora_alpha=16
    lora_dropout=0.05

    lora_config_image = LoraConfig(
        inference_mode=False,
        r=r,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        task_type='CAUSAL_LM',
        attn_weight=model_args.attn_weight,
        use_hashed_lora_a=model_args.use_hashed_lora_a,
        hash_compression=model_args.hash_compression_image,
        hash_use_xi=model_args.hash_use_xi_image,
        hash_seed=model_args.hash_seed_image
    )

    lora_config_text = LoraConfig(
        inference_mode=False,
        r=r,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        task_type='CAUSAL_LM',
        attn_weight=model_args.attn_weight,
        use_hashed_lora_a=model_args.use_hashed_lora_a,
        hash_compression=model_args.hash_compression_text,
        hash_use_xi=model_args.hash_use_xi_text,
        hash_seed=model_args.hash_seed_text
    )

    model=PeftMixedModel(model,lora_config_image,adapter_name='image')
    model.add_adapter('text',lora_config_text)
    model.set_adapter(['image','text'])

    
    if dist.get_rank() == 0:
        print('=' * 100)
        print(f'[CHECK] Checking attn_weight in LoRA layers after initialization...')
        print(f'[CHECK] Expected attn_weight from config: {model_args.attn_weight}')
        for name, module in model.named_modules():
            if hasattr(module, 'attn_weight'):
                print(f'[CHECK] {name}: attn_weight = {module.attn_weight}')
        print('=' * 100)

    for name, param in model.named_parameters():
        if('model.multi_modal_projector' in name):
            param.requires_grad = True
        elif('lora' in name):
            if 'xiW' in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
        else:
            param.requires_grad = False

    
#==============================================

    if dist.get_rank() == 0:
        logger.info('trainable parameters: ')
        for name, param in model.named_parameters():
            if param.requires_grad:
                logger.info(name)
    



    train_dataset=TrainDataset(model_args,image_processor,tokenizer)

    collator = DataCollatorForTrainDataset()

    model.cuda()
    model.train()

    from transformers import TrainerCallback

    class SaveReconstructedLoRACallback(TrainerCallback):
        """
        After each checkpoint save, transform pytorch_model.bin in-place:
        replace HashedLinear's lora_h_weight with reconstructed standard weight.
        This makes the checkpoint directly loadable without --use_hashed_lora_a.
        """
        def _transform_checkpoint(self, save_dir, model):
            """Load checkpoint from disk, replace lora_h_weight -> weight, save back."""
            actual_model = model.module if hasattr(model, 'module') else model

            safetensors_path = os.path.join(save_dir, 'model.safetensors')
            pytorch_bin_path = os.path.join(save_dir, 'pytorch_model.bin')

            if os.path.exists(safetensors_path):
                from safetensors.torch import load_file, save_file
                ckpt_path = safetensors_path
                state_dict = load_file(safetensors_path)
                use_safetensors = True
            elif os.path.exists(pytorch_bin_path):
                ckpt_path = pytorch_bin_path
                state_dict = torch.load(pytorch_bin_path, map_location='cpu')
                use_safetensors = False
            else:
                print(f"[SaveReconstructedLoRA] No model checkpoint found in {save_dir}, skipping.")
                return

            hashed_modules = {}
            for name, module in actual_model.named_modules():
                if isinstance(module, HashedLinear):
                    hashed_modules[name + '.lora_h_weight'] = module

            if not hashed_modules:
                return

            replaced_count = 0
            for old_key, module in hashed_modules.items():
                if old_key in state_dict:
                    full_A = module.reconstruct_full_lora_A().cpu()
                    new_key = old_key.replace('.lora_h_weight', '.weight')
                    del state_dict[old_key]
                    state_dict[new_key] = full_A
                    replaced_count += 1

            if use_safetensors:
                save_file(state_dict, ckpt_path)
            else:
                torch.save(state_dict, ckpt_path)

            for extra in ['adapter_model.bin', 'adapter_model.safetensors']:
                p = os.path.join(save_dir, extra)
                if os.path.exists(p):
                    os.remove(p)

            print(f"[SaveReconstructedLoRA] Transformed {replaced_count} HashedLinear(lora_h_weight) -> standard(weight) in {ckpt_path}")

        def on_save(self, args, state, control, model=None, **kwargs):
            if model is None:
                return
            if args.local_rank not in (0, -1):
                return
            actual_model = model.module if hasattr(model, 'module') else model
            has_hashed = any(
                isinstance(mod, HashedLinear)
                for mod in actual_model.modules()
            )
            if not has_hashed:
                return
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            print(f"\n[Callback] Transforming checkpoint-{state.global_step}: lora_h_weight -> standard weight ...")
            self._transform_checkpoint(ckpt_dir, model)

    save_lora_callback = SaveReconstructedLoRACallback()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=collator,
        callbacks=[save_lora_callback],
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model()

        if dist.get_rank() == 0:
            save_lora_callback._transform_checkpoint(training_args.output_dir, model)

        metrics = train_result.metrics
        try:
            metrics['train_samples'] = len(train_dataset)
        except:
            metrics['train_samples'] = -1

        trainer.log_metrics('train', metrics)
        trainer.save_metrics('train', metrics)
        trainer.save_state()




