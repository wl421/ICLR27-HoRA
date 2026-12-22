
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List
import transformers

@dataclass
class ModelArguments:  
    # llm
    model_name_or_path: Optional[str] = field(default="pretrain/video-llama2/Mistral-7B-Instruct-v0.2")
    freeze_backbone: bool = field(default=True, metadata={"help": "Whether to freeze the LLM backbone."})
    llm_name: str = field(default='qwen')
    ## visual module
    vit_ckpt_path: str = field(default='pretrain/openai-clip-vit-large-patch14-224')
    select_layer_list = [14,23]
    select_feature: str = field(default='patch')
    image_size: int = field(default=224)
    patch_size: int = field(default=14)
    visual_query_token_nums: int = field(default=32)
    ## audio module
    BEATs_ckpt_path: str = field(default='pretrain/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt')
    audio_query_token_nums: int = field(default=32)
    ## seg module
    prompt_embed_dim: int = field(default=256)
    mask_decoder_transformer_depth: int = field(default=2)
    low_res_mask_size: int = field(default=112)
    image_scale_nums: int = field(default=2)
    token_nums_per_scale: int = field(default=3)
    avs_query_num: int = field(default=300)
    num_classes: int = field(default=1)
    query_generator_num_layers: int = field(default=2)


@dataclass
class InferenceArguments:
    # used for inference
    ckpt_dir: str = field(default='')
    batch_size: int = field(default=1, metadata={"help": "Batch size for inference"})
    inference_output_dir: str = field(default='', metadata={"help": "Output directory for inference results. If empty, defaults to {ckpt_dir}/inference_results"})
    
    # for infer avs
    adapter_ckpt_path: str = field(default=None)
    test_name: str = field(default='test') # for ref-avs: test_u,test_s,test_n
    cut_folds:  int = field(default=2)

    device: str = field(default='cuda:0')
    

@dataclass
class DataArguments:
    # pretrain
    video_frame_nums: int = field(default=8)
    image_size = ModelArguments.image_size
    image_caption_task: bool = field(default=False)
    video_caption_task: bool = field(default=False)
    audio_caption_task: bool = field(default=False)
    # fine-tune
    avqa_task: bool = field(default=False)
    ave_task: bool = field(default=False)
    multi_frames: bool = field(default=False) # avs task input single frame



@dataclass
class TrainingArguments(transformers.TrainingArguments):
    optim: str = field(default="adamw_torch")
    mm_projector_lr: Optional[float] = None
    freeze_mm_mlp_adapter: bool = field(default=False)
    remove_unused_columns: bool = field(default=False)
    cache_dir: Optional[str] = field(default=None)
    # Training Data Arguments 
    group_by_modality_length: bool = field(default=False)
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    # Lora or Quant Arguments
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=32,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 444
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    primary_weight: float = field(default=0.6, metadata={"help": "Primary expert weight for soft modality routing (rest split equally among others)"})
    attn_standard_lora: bool = field(
        default=False,
        metadata={"help": "If True, attention modules (q/k/v/o_proj) use standard LoRA "
                           "(single A + single B), and MLP modules (gate/up/down_proj) use "
                           "HydraLoRA-Mask (shared A + N B experts with soft modality routing). "
                           "If False (legacy), all modules use HydraLoRA-Mask."}
    )


    ## my
    reserved_modality: str = field(default=None)
    loramethod: str = field(default=None)
    blc_alpha: float = field(default=0.5)
    blc_weight: float = field(default=0.5)

    audio_branch: bool = field(default=False)
    visual_branch: bool = field(default=False)

    save_modules: str = field(default='vl_projector,al_projector,lora')

    exp_desc: str = field(default='exp')
    
    # Feature Hashing Parameters for LoRA compression - Global settings
    use_hashed_lora_a: bool = field(
        default=False,
        metadata={'help': 'Whether to use HashedLinear for LoRA A matrix compression'}
    )
    
    # Visual Modality Hash Parameters
    visual_hash_compression: float = field(
        default=0.5,
        metadata={'help': 'Compression ratio for visual LoRA (0~1), e.g., 0.5 means 50% compression'}
    )
    visual_hash_use_xi: bool = field(
        default=False,
        metadata={'help': 'Whether to use sign hashing for visual LoRA to reduce hash collision effects'}
    )
    visual_hash_seed: int = field(
        default=2,
        metadata={'help': 'FIXED random seed for visual hash function (MUST be same for train and inference!)'}
    )
    
    # Audio Modality Hash Parameters  
    audio_hash_compression: float = field(
        default=0.3,
        metadata={'help': 'Compression ratio for audio LoRA (0~1), e.g., 0.3 means 30% compression'}
    )
    audio_hash_use_xi: bool = field(
        default=True,
        metadata={'help': 'Whether to use sign hashing for audio LoRA to reduce hash collision effects'}
    )
    audio_hash_seed: int = field(
        default=3,
        metadata={'help': 'FIXED random seed for audio hash function (MUST be same for train and inference!)'}
    )
    
    # Text/LLM Modality Hash Parameters
    text_hash_compression: float = field(
        default=0.7,
        metadata={'help': 'Compression ratio for text LoRA (0~1), e.g., 0.7 means 70% compression'}
    )
    text_hash_use_xi: bool = field(
        default=False,
        metadata={'help': 'Whether to use sign hashing for text LoRA to reduce hash collision effects'}
    )
    text_hash_seed: int = field(
        default=5,
        metadata={'help': 'FIXED random seed for text hash function (MUST be same for train and inference!)'}
    )

    # L1 Regularization on LoRA A matrices
    l1_lambda: float = field(
        default=0.0,
        metadata={'help': 'L1 regularization coefficient for LoRA A matrices. '
                  '0.0 means disabled. Typical range: 1e-5 ~ 1e-3.'}
    )

    # Hashed B parameters for HydraLoRA + Hash B compression (per-expert)
    use_hashed_lora_b: bool = field(
        default=False,
        metadata={'help': 'Whether to use HashedLinear for HydraLoRA B expert matrix compression'}
    )
    # B0 expert
    b0_hash_compression: float = field(default=0.5, metadata={'help': 'Compression ratio for B0 expert (0~1)'})
    b0_hash_use_xi: bool = field(default=True, metadata={'help': 'Sign hashing for B0 expert'})
    b0_hash_seed: int = field(default=42, metadata={'help': 'Hash seed for B0 expert'})
    # B1 expert
    b1_hash_compression: float = field(default=0.5, metadata={'help': 'Compression ratio for B1 expert (0~1)'})
    b1_hash_use_xi: bool = field(default=True, metadata={'help': 'Sign hashing for B1 expert'})
    b1_hash_seed: int = field(default=43, metadata={'help': 'Hash seed for B1 expert'})
    # B2 expert
    b2_hash_compression: float = field(default=0.5, metadata={'help': 'Compression ratio for B2 expert (0~1)'})
    b2_hash_use_xi: bool = field(default=True, metadata={'help': 'Sign hashing for B2 expert'})
    b2_hash_seed: int = field(default=44, metadata={'help': 'Hash seed for B2 expert'})
