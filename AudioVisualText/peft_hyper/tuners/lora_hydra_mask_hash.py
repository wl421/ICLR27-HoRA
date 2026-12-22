# coding=utf-8
# HydraLoRA-Mask + Hashed B
# ------------------------------------------------------------
# Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).
# Compress N B-expert matrices using feature hashing.
# Virtual weight w_ij = lora_h_weight_i[hash(i, j)] for each B_i.
# Key points:
# 1) Keep A as nn.Linear with kaiming init (same as lora_hydra_mask).
# 2) B uses HashedB but reset_parameters uses zero initialization.
# This preserves LoRA init: W_base + 0 = W_base.
# 3) Each B_i uses independent hash_seed for independent mapping.
# 4) reconstruct_standard_state_dict expands lora_h_weight when saving.
# Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).0
# Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).1

import math
import os
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import PeftConfig, PeftType, transpose
from .hashed_layer import HashedLinear
# Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).2
from .lora_hydra_mask import StandardLoraLinear


# ---------------------------------------------------------------------------
# HashedB: HashedLinear with ZERO init (preserves LoRA identity at t=0)
# ---------------------------------------------------------------------------
class HashedB(HashedLinear):
    """Same as HashedLinear, but initializes ``lora_h_weight`` to zeros.

    This matches the usual LoRA B convention: at t=0 the LoRA branch does not perturb outputs.
    Since every virtual entry B[i,j] = lora_h_weight[hash(i,j)] is zero, the reconstructed B is all-zero.
    """

    def reset_parameters(self):
        with torch.no_grad():
            self.lora_h_weight.zero_()
        if self.use_bias and self.h_bias is not None:
            with torch.no_grad():
                self.h_bias.zero_()

    def reconstruct_B(self):
        """Reconstruct the full B matrix with shape (out_features, in_features) = (out, r); detached copy."""
        weight = self.lora_h_weight[self.idxW]
        if self.xi and self.xiW is not None:
            weight = weight * self.xiW
        return weight.detach().clone()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class LoraConfig(PeftConfig):
    r: int = field(default=8, metadata={"help": "Lora attention dimension"})
    target_modules: Optional[Union[List[str], str]] = field(default=None)
    lora_alpha: int = field(default=16)
    lora_nums: int = field(default=3, metadata={"help": "Number of B expert matrices"})
    lora_dropout: float = field(default=0.05)
    primary_weight: float = field(default=0.6,
        metadata={"help": "Weight of primary (matched-modality) expert"})
    attn_standard_lora: bool = field(
        default=False,
        metadata={"help": "If True, attention modules use standard LoRA (single A + single B, "
                          "NOT hashed). MLP modules still use HydraLoRA-Mask + HashedB."}
    )
    attn_module_names: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).3
    b_hash_compressions: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    b_hash_use_xis: List[bool] = field(default_factory=lambda: [True, True, True])
    b_hash_seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    # ------------------------------------------------------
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
# HydraLoRA-Mask + HashedB Linear
#   shared A (nn.Linear) + N HashedB experts + soft modality routing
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
        b_hash_compressions: Optional[List[float]] = None,
        b_hash_use_xis: Optional[List[bool]] = None,
        b_hash_seeds: Optional[List[int]] = None,
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        module_id: int = 0,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha,
                           lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.lora_num = lora_nums
        self.fan_in_fan_out = fan_in_fan_out
        self.primary_weight = primary_weight
        self.secondary_weight = (1.0 - primary_weight) / max(lora_nums - 1, 1)
        self.module_id = module_id

        # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).4
        if b_hash_compressions is None:
            b_hash_compressions = [0.5] * lora_nums
        if b_hash_use_xis is None:
            b_hash_use_xis = [True] * lora_nums
        if b_hash_seeds is None:
            b_hash_seeds = list(range(42, 42 + lora_nums))

        # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).5
        def _pad(lst, n, default):
            return list(lst) + [default] * (n - len(lst)) if len(lst) < n else list(lst)
        b_hash_compressions = _pad(b_hash_compressions, lora_nums, 0.5)
        b_hash_use_xis = _pad(b_hash_use_xis, lora_nums, True)
        b_hash_seeds = _pad(b_hash_seeds, lora_nums, 42)

        self.b_hash_compressions = b_hash_compressions
        self.b_hash_use_xis = b_hash_use_xis
        self.b_hash_seeds = b_hash_seeds

        if r > 0:
            # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).6
            self.lora_A = nn.Linear(in_features, r, bias=False)

            # Per-modality HashedB experts
            # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).7
            #   in_features = r, out_features = out_features
            for i in range(self.lora_num):
                hashed_b = HashedB(
                    in_features=r,
                    out_features=out_features,
                    compression=b_hash_compressions[i],
                    xi=b_hash_use_xis[i],
                    bias=False,
                    hash_seed=b_hash_seeds[i],
                    module_id=module_id * self.lora_num + i,
                    dtype=torch.bfloat16,
                )
                setattr(self, f"lora_B{i}", hashed_b)

            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False

        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            # A: kaiming
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).8
            for i in range(self.lora_num):
                b = getattr(self, f"lora_B{i}")
                if isinstance(b, HashedB):
                    b.reset_parameters()
                else:
                    nn.init.zeros_(b.weight)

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
# HydraLoraHashModel – replaces target modules with Hash-B Linear
# ---------------------------------------------------------------------------
class HydraLoraHashModel(torch.nn.Module):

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

        # Based on lora_hydra_mask (shared A + per-modality B + soft-mask routing).9
        hydra_kwargs = {
            "r": self.peft_config.r,
            "lora_alpha": self.peft_config.lora_alpha,
            "lora_dropout": self.peft_config.lora_dropout,
            "lora_nums": self.peft_config.lora_nums,
            "primary_weight": self.peft_config.primary_weight,
            "b_hash_compressions": list(self.peft_config.b_hash_compressions),
            "b_hash_use_xis": list(self.peft_config.b_hash_use_xis),
            "b_hash_seeds": list(self.peft_config.b_hash_seeds),
            "fan_in_fan_out": self.peft_config.fan_in_fan_out,
            "merge_weights": (self.peft_config.merge_weights or self.peft_config.inference_mode)
            and not is_hf_device_map_available,
        }
        # Compress N B-expert matrices using feature hashing.0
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
        module_counter = 0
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
                    if use_std_for_attn and target_name in attn_names:
                        # Compress N B-expert matrices using feature hashing.1
                        new_module = StandardLoraLinear(
                            target.in_features, target.out_features,
                            bias=bias, **std_kwargs,
                        )
                    else:
                        # Compress N B-expert matrices using feature hashing.2
                        new_module = Linear(
                            target.in_features, target.out_features,
                            bias=bias, module_id=module_counter, **hydra_kwargs,
                        )
                    self._replace_module(parent, target_name, new_module, target)
                module_counter += 1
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
class HydraHashPeftModelForCausalLM(torch.nn.Module):

    def __init__(self, model, peft_config):
        super().__init__()
        self.peft_config = peft_config
        self.base_model = HydraLoraHashModel(peft_config, model)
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
# State-dict reconstruction: HashedB -> standard lora_B{i}.weight
# ---------------------------------------------------------------------------
def reconstruct_standard_state_dict(model):
    """Rebuild a hash-format checkpoint into a **standard lora_hydra_mask** ``state_dict``:

    - MLP layers (HydraLoRA-Mask + HashedB):
        ``lora_A.weight`` (copied as-is) + three reconstructed ``lora_B{i}.weight``
    - Attention layers (``StandardLoraLinear``, when ``attn_standard_lora`` is enabled):
        ``lora_A.weight`` + ``lora_B.weight`` (copied as-is)

    Inference can then load with standard ``lora_hydra_mask.py`` (with ``attn_standard_lora=True``)
    without depending on hash-specific details.
    """
    new_sd = {}

    for name, module in model.named_modules():
        if isinstance(module, Linear):
            # Compress N B-expert matrices using feature hashing.3
            if hasattr(module, "lora_A"):
                new_sd[f"{name}.lora_A.weight"] = module.lora_A.weight.detach().cpu().clone()
            for i in range(module.lora_num):
                b_mod = getattr(module, f"lora_B{i}")
                if isinstance(b_mod, HashedB):
                    full_b = b_mod.reconstruct_B().cpu()
                else:
                    full_b = b_mod.weight.detach().cpu().clone()
                new_sd[f"{name}.lora_B{i}.weight"] = full_b

        elif isinstance(module, StandardLoraLinear):
            # Compress N B-expert matrices using feature hashing.4
            if hasattr(module, "lora_A"):
                new_sd[f"{name}.lora_A.weight"] = module.lora_A.weight.detach().cpu().clone()
            if hasattr(module, "lora_B"):
                new_sd[f"{name}.lora_B.weight"] = module.lora_B.weight.detach().cpu().clone()

    return new_sd


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def get_peft_model(model, peft_config):
    """Wrap *model* with HydraLoRA-Mask + Hashed B and return a PeftModel-compatible object."""
    model_config = model.config.to_dict()
    peft_config.base_model_name_or_path = model.__dict__.get("name_or_path", None)
    if peft_config.target_modules is None:
        from peft_hyper.mapping import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING
        if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
            raise ValueError("Please specify `target_modules` in `peft_config`")
        peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[
            model_config["model_type"]]
    return HydraHashPeftModelForCausalLM(model, peft_config)
