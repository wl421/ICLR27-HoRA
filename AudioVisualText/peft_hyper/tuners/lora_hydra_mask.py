# coding=utf-8
# HydraLoRA-Mask: Asymmetric LoRA with shared A + multiple B + soft modality routing
# Based on HydraLoRA (Tian et al., 2024), uses modality_mask to produce
# weighted combination of experts (soft routing) instead of learned router.

import math
import os
import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import PeftConfig, PeftType, transpose


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class LoraConfig(PeftConfig):
    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex expression of the module names to replace with HydraLoRA-Mask."},
    )
    lora_alpha: int = field(default=16, metadata={"help": "Lora alpha"})
    lora_nums: int = field(default=3, metadata={"help": "Number of B expert matrices (one per modality)"})
    lora_dropout: float = field(default=0.05, metadata={"help": "Lora dropout"})
    primary_weight: float = field(default=0.6, metadata={"help": "Weight for the primary (matched-modality) expert"})
    attn_standard_lora: bool = field(
        default=False,
        metadata={"help": "If True, attention modules (q/k/v/o_proj) use standard LoRA "
                          "instead of HydraLoRA-Mask (shared A + N B experts)."}
    )
    attn_module_names: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"],
        metadata={"help": "Names of attention modules to be treated as standard LoRA "
                          "when attn_standard_lora=True."}
    )
    merge_weights: bool = field(default=False)
    fan_in_fan_out: bool = field(default=False)
    enable_lora: Optional[List[bool]] = field(default=None)
    bias: str = field(default="none")
    modules_to_save: Optional[List[str]] = field(default=None)

    def __post_init__(self):
        self.peft_type = PeftType.LORA


# ---------------------------------------------------------------------------
# LoraLayer base
# ---------------------------------------------------------------------------
class LoraLayer:
    def __init__(self, r, lora_alpha, lora_dropout, merge_weights):
        self.r = r
        self.lora_alpha = lora_alpha
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        self.merged = False
        self.merge_weights = merge_weights
        self.disable_adapters = False


# ---------------------------------------------------------------------------
# StandardLoraLinear: single A + single B LoRA for attention.
# Accepts modality_mask but ignores it to keep the same interface.
# ---------------------------------------------------------------------------
class StandardLoraLinear(nn.Linear, LoraLayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha,
                           lora_dropout=lora_dropout, merge_weights=merge_weights)
        self.fan_in_fan_out = fan_in_fan_out

        if r > 0:
            self.lora_A = nn.Linear(in_features, r, bias=False)
            self.lora_B = nn.Linear(r, out_features, bias=False)
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False

        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        if hasattr(self, "lora_A"):
            self.lora_A.train(mode)
            self.lora_B.train(mode)

    def eval(self):
        nn.Linear.eval(self)
        if hasattr(self, "lora_A"):
            self.lora_A.eval()
            self.lora_B.eval()

    def forward(self, x: torch.Tensor, modality_mask=None):
        # modality_mask is intentionally ignored
        prev_dtype = x.dtype
        x = x.to(self.weight.dtype)
        result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.r > 0 and not self.merged and not self.disable_adapters:
            result = result + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return result.to(prev_dtype)


# ---------------------------------------------------------------------------
# HydraLoRA-Mask Linear: shared A + N expert B's + soft modality routing
# ---------------------------------------------------------------------------
class Linear(nn.Linear, LoraLayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_nums: int = 3,
        lora_dropout: float = 0.0,
        primary_weight: float = 0.6,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha,
                           lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.lora_num = lora_nums
        self.fan_in_fan_out = fan_in_fan_out
        self.primary_weight = primary_weight
        self.secondary_weight = (1.0 - primary_weight) / max(lora_nums - 1, 1)

        if r > 0:
            # Shared A matrix
            self.lora_A = nn.Linear(in_features, r, bias=False)
            # Per-modality B expert matrices
            for i in range(self.lora_num):
                setattr(self, f"lora_B{i}", nn.Linear(r, out_features, bias=False))

            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False

        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            for i in range(self.lora_num):
                nn.init.zeros_(getattr(self, f"lora_B{i}").weight)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        if hasattr(self, "lora_A"):
            self.lora_A.train(mode)
            for i in range(self.lora_num):
                getattr(self, f"lora_B{i}").train(mode)

    def eval(self):
        nn.Linear.eval(self)
        if hasattr(self, "lora_A"):
            self.lora_A.eval()
            for i in range(self.lora_num):
                getattr(self, f"lora_B{i}").eval()

    def forward(self, x: torch.Tensor, modality_mask=None):
        prev_dtype = x.dtype
        x = x.to(self.weight.dtype)
        result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        if self.r > 0 and not self.merged and not self.disable_adapters:
            after_A = self.lora_A(self.lora_dropout(x))

            if modality_mask is not None and len(modality_mask) >= self.lora_num:
                pw = self.primary_weight
                sw = self.secondary_weight
                for i in range(self.lora_num):
                    expert_out = getattr(self, f"lora_B{i}")(after_A) * self.scaling
                    w_i = modality_mask[i] * pw
                    for j in range(self.lora_num):
                        if j != i:
                            w_i = w_i + modality_mask[j] * sw
                    result = result + w_i * expert_out
            else:
                result = result + self.lora_B0(after_A) * self.scaling

        return result.to(prev_dtype)


# ---------------------------------------------------------------------------
# Trainability helper
# ---------------------------------------------------------------------------
def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoraLayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# HydraLoraModel – replaces target modules with HydraLoRA-Mask Linear
# ---------------------------------------------------------------------------
class HydraLoraModel(torch.nn.Module):

    def __init__(self, config, model):
        super().__init__()
        self.peft_config = config
        self.model = model
        self._find_and_replace()
        mark_only_lora_as_trainable(self.model, self.peft_config.bias)
        self.forward = self.model.forward

    def _find_and_replace(self):
        is_target_modules_in_base_model = False
        is_hf_device_map_available = hasattr(self.model, "hf_device_map")

        # kwargs for HydraLoRA-Mask (MLP) layers.
        hydra_kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "lora_nums": self.peft_config.lora_nums,
            "primary_weight": self.peft_config.primary_weight,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": (self.peft_config.merge_weights or self.peft_config.inference_mode)
            and not is_hf_device_map_available,
        }
        # kwargs for standard LoRA (attention) layers.
        std_kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": (self.peft_config.merge_weights or self.peft_config.inference_mode)
            and not is_hf_device_map_available,
        }

        attn_names = set(self.peft_config.attn_module_names)
        use_std_for_attn = bool(self.peft_config.attn_standard_lora)

        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            if isinstance(self.peft_config.target_modules, str):
                target_module_found = re.fullmatch(self.peft_config.target_modules, key)
            else:
                target_module_found = any(
                    key.endswith(target_key) for target_key in self.peft_config.target_modules
                )
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = self._get_submodules(key)
                bias = target.bias is not None
                if isinstance(target, torch.nn.Linear) and self.peft_config.enable_lora is None:
                    # Dispatch by module name and feature switches.
                    if use_std_for_attn and target_name in attn_names:
                        new_module = StandardLoraLinear(
                            target.in_features, target.out_features, bias=bias, **std_kwargs
                        )
                    else:
                        new_module = Linear(
                            target.in_features, target.out_features, bias=bias, **hydra_kwargs
                        )
                    self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {self.peft_config.target_modules} not found in the base model."
            )

    def _get_submodules(self, key):
        parent = self.model.get_submodule(".".join(key.split(".")[:-1]))
        target_name = key.split(".")[-1]
        target = self.model.get_submodule(key)
        return parent, target, target_name

    @staticmethod
    def _replace_module(parent_module, child_name, new_module, old_module):
        setattr(parent_module, child_name, new_module)
        new_module.weight = old_module.weight
        if old_module.bias is not None:
            new_module.bias = old_module.bias
        if getattr(old_module, "state", None) is not None:
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)
        for name, module in new_module.named_modules():
            if "lora_" in name:
                module.to(device=old_module.weight.device, dtype=old_module.weight.dtype)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    @property
    def modules_to_save(self):
        return None

    def get_peft_config_as_dict(self, inference: bool = False):
        config = {k: v.value if isinstance(v, Enum) else v for k, v in asdict(self.peft_config).items()}
        if inference:
            config["inference_mode"] = True
        return config

    def _set_adapter_layers(self, enabled=True):
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.disable_adapters = not enabled

    def enable_adapter_layers(self):
        self._set_adapter_layers(enabled=True)

    def disable_adapter_layers(self):
        self._set_adapter_layers(enabled=False)


# ---------------------------------------------------------------------------
# PeftModel-compatible wrapper
# ---------------------------------------------------------------------------
class HydraPeftModelForCausalLM(torch.nn.Module):
    """Minimal PeftModel-compatible wrapper for HydraLoRA-Mask."""

    def __init__(self, model, peft_config):
        super().__init__()
        self.peft_config = peft_config
        self.base_model = HydraLoraModel(peft_config, model)
        self.config = model.config
        self.modules_to_save = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.base_model.model.generate(*args, **kwargs)

    def get_model(self):
        return self.base_model.model.get_model()

    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        if state_dict is not None:
            torch.save(state_dict, os.path.join(save_directory, "adapter_model.bin"))
        config_dict = self.base_model.get_peft_config_as_dict()
        with open(os.path.join(save_directory, "adapter_config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    def initialize_MM_tokenizer(self, tokenizer):
        return self.base_model.model.initialize_MM_tokenizer(tokenizer)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def get_peft_model(model, peft_config):
    """Wrap *model* with HydraLoRA-Mask adapters and return a PeftModel-compatible object."""
    model_config = model.config.to_dict()
    peft_config.base_model_name_or_path = model.__dict__.get("name_or_path", None)
    if peft_config.target_modules is None:
        from peft_hyper.mapping import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING
        if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
            raise ValueError("Please specify `target_modules` in `peft_config`")
        peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[model_config["model_type"]]
    return HydraPeftModelForCausalLM(model, peft_config)
