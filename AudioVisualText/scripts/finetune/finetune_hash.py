import os,sys
sys.path.append(os.getcwd())
from os.path import join
import pathlib
import json
import torch
from dataclasses import asdict
import transformers

from configs.unified_config import ModelArguments,DataArguments,TrainingArguments


from dataset.unified_dataset import get_dataset_collator

from trainer import UnifiedTrainer

from utils.util import set_seed,rank0_print,find_all_linear_names,rank0write2txt
from utils.deepspeed_utils import *
import os

local_rank = None
from transformers import TrainerCallback
from peft_hyper.tuners.hashed_layer import HashedLinear
from collections import OrderedDict


class SaveCleanLoRACallback(TrainerCallback):

    def on_save(self, args, state, control, model=None, **kwargs):
        if args.use_hashed_lora_a and (args.local_rank == 0 or args.local_rank == -1):
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            
            a_matrices = {}
            b_matrices = {}
            b_matrices = {}
            for key, param in model.named_parameters():
                if 'lora_B' in key:
                    clean_key = key + '.weight' if not key.endswith('.weight') else key
                    b_matrices[clean_key] = param.detach().clone()
            
            for name, module in model.named_modules():
                if isinstance(module, HashedLinear):
                    full_A = module.reconstruct_full_lora_A()
                    if 'lora_A' in name:
                        lora_a_key = name + '.weight' if not name.endswith('.weight') else name
                    else:
                        lora_a_key = name + '.lora_A.weight'
                    a_matrices[lora_a_key] = full_A
            
            # Sort and merge adapter groups by hierarchy.
            final_state_dict = OrderedDict()
            layer_proj_groups = {}
            
            for key in a_matrices.keys():
                parts = key.split('.')
                if len(parts) >= 5 and 'layers' in parts:
                    layer_idx = parts[parts.index('layers') + 1]
                    proj_parts = []
                    for i, part in enumerate(parts):
                        if 'lora_A' in part:
                            proj_parts = parts[:i]
                            break
                    proj_path = '.'.join(proj_parts)
                    group_key = f"{layer_idx}_{proj_path}"
                    
                    if group_key not in layer_proj_groups:
                        layer_proj_groups[group_key] = {'A': [], 'B': [], 'base_path': proj_path}
                    
                    if 'lora_A0' in key: layer_proj_groups[group_key]['A'].append((0, key))
                    elif 'lora_A1' in key: layer_proj_groups[group_key]['A'].append((1, key))
                    elif 'lora_A2' in key: layer_proj_groups[group_key]['A'].append((2, key))
            
            for group_key, group_data in layer_proj_groups.items():
                base_path = group_data['base_path']
                for b_key in b_matrices.keys():
                    if base_path in b_key and 'lora_B0' in b_key:
                        group_data['B'].append((0, b_key))
                        break
                        
            sorted_groups = sorted(layer_proj_groups.items(), key=lambda x: (
                int(x[0].split('_')[0]), x[1]['base_path']
            ))
            
            for group_key, group_data in sorted_groups:
                for _, a_key in sorted(group_data['A']):
                    final_state_dict[a_key] = a_matrices[a_key]
                for _, b_key in sorted(group_data['B']):
                    final_state_dict[b_key] = b_matrices[b_key]
            
            save_path = os.path.join(ckpt_dir, 'adapter_model.bin')
            torch.save(final_state_dict, save_path)

            try:
                non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
            except Exception as e:
                non_lora_state_dict = OrderedDict()
                for name, param in model.named_parameters():
                    if param.requires_grad and 'lora_' not in name:
                        clean_name = name.replace("base_model.model.", "") if "base_model.model." in name else name
                        non_lora_state_dict[clean_name] = param.detach().cpu().clone()

            non_lora_save_path = os.path.join(ckpt_dir, 'non_lora_trainables.bin')
            torch.save(non_lora_state_dict, non_lora_save_path)

def train(attn_implementation=None):
    global local_rank
    set_seed(42)

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    output_dir = training_args.output_dir
    saved_config = {
        'model_args':asdict(model_args),
        'data_args':asdict(data_args),
        'training_args':asdict(training_args)
    }
    os.makedirs(output_dir,exist_ok=True)
    with open(join(output_dir,'saved_config.json'),'w') as f:
        f.write(json.dumps(saved_config,indent=4))

    if model_args.llm_name == 'llama':
        d_model = 4096
    elif model_args.llm_name == 'qwen':
        d_model = 3584

    local_rank = training_args.local_rank
    compute_dtype = torch.float32
    if training_args.fp16:
        compute_dtype = torch.float16
    elif training_args.bf16:
        compute_dtype = torch.bfloat16
    
    pretrain_model_name_or_path = model_args.model_name_or_path
    if model_args.llm_name == 'llama':
        from models.unified_llama import UnifiedForCausalLM
        from transformers import LlamaConfig
        config = LlamaConfig.from_pretrained(pretrain_model_name_or_path, local_files_only=True)
        config._attn_implementation = attn_implementation
        model = UnifiedForCausalLM.from_pretrained(
            pretrain_model_name_or_path,
            config=config,
            torch_dtype=compute_dtype
        )
    elif model_args.llm_name == 'qwen':
        from models.unified_qwen import UnifiedForCausalLM
        from transformers import Qwen2Config
        config = Qwen2Config.from_pretrained(pretrain_model_name_or_path, local_files_only=True)
        config._attn_implementation = attn_implementation
        model = UnifiedForCausalLM.from_pretrained(
            pretrain_model_name_or_path,
            config=config,
            torch_dtype=compute_dtype
        )

    model.config.use_cache = False

    if model_args.freeze_backbone:
        model.model.requires_grad_(False)

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        ### Use hashed LoRA
        from peft_hyper.tuners.lora_hash import LoraConfig,get_peft_model
        lora_trainable="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj"
        target_modules = lora_trainable.split(',')
        lora_rank = training_args.lora_r
        lora_alpha = 16
        lora_dropout = 0.05
        # lora_nums = int(len(str(training_args.lora_r)))
        lora_nums = 3
        print('lora_nums: ',lora_nums)
        modules_to_save = None
        
        # Create PEFT config with Feature Hashing parameters
        peft_config = LoraConfig(
            task_type = "CAUSAL_LM",
            target_modules = target_modules,
            inference_mode = False,
            r = lora_rank, 
            loramethod= training_args.loramethod,
            reserved_modality=training_args.reserved_modality,
            lora_alpha = lora_alpha,
            lora_dropout = lora_dropout,
            lora_nums = lora_nums,
            blc_alpha= training_args.blc_alpha,
            blc_weight=training_args.blc_weight,
            # Feature Hashing parameters
            use_hashed_lora_a=training_args.use_hashed_lora_a,
            # Multi-modal specific hashing parameters
            visual_hash_compression=training_args.visual_hash_compression,
            visual_hash_use_xi=training_args.visual_hash_use_xi,
            visual_hash_seed=training_args.visual_hash_seed,
            audio_hash_compression=training_args.audio_hash_compression,
            audio_hash_use_xi=training_args.audio_hash_use_xi,
            audio_hash_seed=training_args.audio_hash_seed,
            text_hash_compression=training_args.text_hash_compression,
            text_hash_use_xi=training_args.text_hash_use_xi,
            text_hash_seed=training_args.text_hash_seed,
        )
        
        # Log Feature Hashing configuration
        # if local_rank == 0:
        #     print("\n" + "="*80)
        #     print("[Multi-Modal Feature Hashing Configuration]")
        #     print(f"  use_hashed_lora_a: {training_args.use_hashed_lora_a}")
        #     if training_args.use_hashed_lora_a:
        #         print("[Per-Modality Hash Parameters]")
        #         print(f"  Visual: compression={training_args.visual_hash_compression}, xi={training_args.visual_hash_use_xi}, seed={training_args.visual_hash_seed}")
        #         print(f"  Audio:  compression={training_args.audio_hash_compression}, xi={training_args.audio_hash_use_xi}, seed={training_args.audio_hash_seed}")
        #         print(f"  Text:   compression={training_args.text_hash_compression}, xi={training_args.text_hash_use_xi}, seed={training_args.text_hash_seed}")
        #     print("="*80 + "\n")
        
        model = get_peft_model(model, peft_config)


    
    if model_args.llm_name == 'llama':
        from transformers import LlamaTokenizer
        tokenizer = LlamaTokenizer.from_pretrained(
            pretrain_model_name_or_path,
            padding_side="left",
            use_fast=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    elif model_args.llm_name == 'qwen':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            pretrain_model_name_or_path,
            padding_side="left",
            use_fast=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    
    ori_tokenizer_vocab_nums = len(tokenizer)
    model.get_model().pad_token_id = tokenizer.pad_token_id

    image_scale_nums = model_args.image_scale_nums
    token_nums_per_scale = model_args.token_nums_per_scale

    model.initialize_MM_tokenizer(tokenizer)
    MM_tokenizer_vocab_nums = len(tokenizer)
    print('ori_tokenizer_vocab_nums: ',ori_tokenizer_vocab_nums,' MM_tokenizer_vocab_nums: ',MM_tokenizer_vocab_nums)

    model.get_model().init_multimodal_modules(visual_branch=training_args.visual_branch,
                                              audio_branch=training_args.audio_branch,
                                              d_model=d_model,vit_ckpt_path=model_args.vit_ckpt_path,
                                              select_layer_list=model_args.select_layer_list,
                                              select_feature=model_args.select_feature,image_size=model_args.image_size,
                                              patch_size=model_args.patch_size,visual_query_token_nums=model_args.visual_query_token_nums,
                                              audio_query_token_nums=model_args.audio_query_token_nums,BEATs_ckpt_path=model_args.BEATs_ckpt_path)


   
    if model_args.llm_name == 'qwen':
        audio_ckpt_dir = 'weight/qwen_avt'
        visual_ckpt_dir = 'weight/qwen_avt'
    else:
        audio_ckpt_dir = 'weight/llama'
        visual_ckpt_dir = 'weight/llama'


    ckpt = torch.load(join(audio_ckpt_dir,'audio_pretrain.bin'),map_location='cpu')
    weight = ckpt.pop('model.embed_tokens.weight',None)
    model.model.load_state_dict(ckpt,strict=False)
    if weight is not None:
        print(f'pop embed weight, shape: {weight.shape} load ckpt from path: {audio_ckpt_dir}')
    
    ckpt = torch.load(join(visual_ckpt_dir,'visual_pretrain.bin'),map_location='cpu')
    weight = ckpt.pop('model.embed_tokens.weight',None)
    model.model.load_state_dict(ckpt,strict=False)
    if weight is not None:
        print(f'pop embed weight, shape: {weight.shape}  load ckpt from path: {visual_ckpt_dir}')


    save_modules = training_args.save_modules
    print(f'save_modules: {save_modules}')
    save_modules = save_modules.split(',')
    for name, param in model.named_parameters():
        require_grad = False
        for target in save_modules:
            if target in name:
                require_grad = True
                break
        param.requires_grad_(require_grad)


    if local_rank == 0:
        with open(join(output_dir,'model_trainable_params.txt'),'w') as f:
            f.write('\n')
        params = []
        for name,param in model.named_parameters():
            if param.requires_grad==True:
                with open(join(output_dir,'model_trainable_params.txt'),'a') as f:
                    f.write(name + '  ' + str(param.shape))
                    f.write('\n')
                params.append(param.numel())
        trainable_params = sum(params) /1e6
        with open(join(output_dir,'model_trainable_params.txt'),'a') as f:
            f.write(f'trainable_params: {trainable_params:.3f}MB')
        # print(f'trainable_params: {trainable_params:.3f}MB')
        
        # Log compression statistics for Feature Hashing
        if training_args.use_hashed_lora_a:
            # print("\n" + "="*80)
            # print("[Feature Hashing Compression Statistics]")
            # print("="*80)
            
            from peft_hyper.tuners.hashed_layer import HashedLinear
            total_virtual_params = 0
            total_compressed_params = 0
            
            for name, module in model.named_modules():
                if isinstance(module, HashedLinear):
                    stats = module.get_compression_stats()
                    total_virtual_params += stats['virtual_params']
                    total_compressed_params += stats['compressed_params']
            
            # if total_virtual_params > 0:
            #     print(f"Total LoRA A matrices (HashedLinear):")
            #     print(f"  Virtual params (uncompressed): {total_virtual_params:,}")
            #     print(f"  Compressed params (actual): {total_compressed_params:,}")
            #     print(f"  Compression ratio: {total_compressed_params/total_virtual_params:.2%}")
            #     print(f"  Params saved: {total_virtual_params - total_compressed_params:,}")
            #     print(f"  Savings: {(1 - total_compressed_params/total_virtual_params)*100:.1f}%")
            # print("="*80 + "\n")

        with open(join(output_dir,'model.txt'),'w') as f:
            f.write(str(model))
    
    image_processor = model.get_model().visual_encoder.image_processor if training_args.visual_branch else None
    dataset, collator = get_dataset_collator(data_args=data_args, tokenizer=tokenizer, 
                                             image_processor=image_processor)
    
    trainer = UnifiedTrainer(model=model, tokenizer=tokenizer, args=training_args,
                             train_dataset=dataset, data_collator=collator)
    trainer.add_callback(SaveCleanLoRACallback())
    
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Trainable: {name}")
    # print(f"[DEBUG] Dataset size: {len(dataset) if dataset else 'None'}")
    # print(f"[DEBUG] Model device: {next(model.parameters()).device}")
    
    # if dataset and len(dataset) > 0:
    #     print("[DEBUG] Testing first batch...")
    #     try:
    #         batch = collator([dataset[0]])
    #         print(f"[DEBUG] Batch keys: {batch.keys() if hasattr(batch, 'keys') else 'not a dict'}")
    #         for key, value in batch.items():
    #             if hasattr(value, 'shape'):
    #                 print(f"[DEBUG] {key} shape: {value.shape}")
    #             elif hasattr(value, '__len__'):
    #                 print(f"[DEBUG] {key} length: {len(value)}")
    #             else:
    #                 print(f"[DEBUG] {key}: {type(value)}")
    #     except Exception as e:
    #         print(f"[DEBUG] Error testing batch: {e}")


    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
            
            if training_args.use_hashed_lora_a:
                
                from peft_hyper.tuners.hashed_layer import HashedLinear
                from collections import OrderedDict
                
                a_matrices = {}
                b_matrices = {}
                
                full_state_dict = model.state_dict()
                
                for key, value in full_state_dict.items():
                    if 'lora_B' in key:
                        clean_key = key + '.weight' if not key.endswith('.weight') else key
                        b_matrices[clean_key] = value.detach().clone()
                
                for name, module in model.named_modules():
                    if isinstance(module, HashedLinear):
                        full_A = module.reconstruct_full_lora_A()
                        
                        if 'lora_A' in name:
                            lora_a_key = name + '.weight' if not name.endswith('.weight') else name
                        else:
                            lora_a_key = name + '.lora_A.weight'
                        
                        a_matrices[lora_a_key] = full_A
                
                # print(f"collected {len(a_matrices)} A matrices and {len(b_matrices)} B matrices")
                
                # sort and combine A and B matrices by LoRA layer structure
                final_state_dict = OrderedDict()
                
                # group by layer and proj type
                layer_proj_groups = {}
                
                for key in a_matrices.keys():
                    parts = key.split('.')
                    if len(parts) >= 5 and 'layers' in parts:
                        layer_idx = parts[parts.index('layers') + 1]
                        proj_parts = []
                        for i, part in enumerate(parts):
                            if 'lora_A' in part:
                                proj_parts = parts[:i]
                                break
                        proj_path = '.'.join(proj_parts)
                        
                        group_key = f"{layer_idx}_{proj_path}"
                        if group_key not in layer_proj_groups:
                            layer_proj_groups[group_key] = {'A': [], 'B': [], 'base_path': proj_path}
                        
                        if 'lora_A0' in key:
                            layer_proj_groups[group_key]['A'].append((0, key))
                        elif 'lora_A1' in key:
                            layer_proj_groups[group_key]['A'].append((1, key))
                        elif 'lora_A2' in key:
                            layer_proj_groups[group_key]['A'].append((2, key))
                
                # Find the matching B matrix for each group.
                for group_key, group_data in layer_proj_groups.items():
                    base_path = group_data['base_path']
                    for b_key in b_matrices.keys():
                        if base_path in b_key and 'lora_B0' in b_key:
                            group_data['B'].append((0, b_key))
                            break
                
                # Sort by layer index and build the final state dict.
                sorted_groups = sorted(layer_proj_groups.items(), key=lambda x: (
                    int(x[0].split('_')[0]),  # layer number
                    x[1]['base_path']  # proj path
                ))
                
                for group_key, group_data in sorted_groups:
                    # Add A matrices first (A0, A1, A2).
                    for _, a_key in sorted(group_data['A']):
                        final_state_dict[a_key] = a_matrices[a_key]
                    
                    # Then append B matrices (B0).
                    for _, b_key in sorted(group_data['B']):
                        final_state_dict[b_key] = b_matrices[b_key]
                
                
                # Save the full LoRA A+B matrix dictionary.
                full_lora_path = os.path.join(training_args.output_dir, 'adapter_model.bin')
                torch.save(final_state_dict, full_lora_path)


if __name__ == "__main__":
    train()



