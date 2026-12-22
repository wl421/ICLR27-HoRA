# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
HashedLinear implementation for LoRA A matrix compression.
Adapted from HashedNets (Chen et al., 2015) for use in LoRA architecture.
"""

import os
import hashlib

import torch
import torch.nn as nn
from torch.nn import Parameter
from torch.nn import init
import math

import xxhash


class HashedLinear(nn.Module):
    """
    Hashed Linear layer for LoRA A matrix compression.
    
    This layer replaces the standard Linear layer in LoRA A with a compressed
    version using hash-based parameter sharing. Multiple virtual weights share
    the same compressed weight through a deterministic hash function.
    
    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension (LoRA rank r)
        compression: Compression ratio (0~1), e.g., 0.5 means 50% of original size
        xi: Whether to use sign hashing to reduce hash collision effects
        bias: Whether to use bias (typically False for LoRA A)
        hash_seed: Random seed for hash function
        module_id: Per-layer id so each HashedLinear gets an independent idxW mapping
            (same seed + shape would otherwise share identical collision patterns).
        dtype: Data type for weights (default: torch.bfloat16)
    """
    _debug_counter = 0
    _cache_dir = None

    @classmethod
    def _get_cache_dir(cls):
        if cls._cache_dir is None:
            d = os.path.join(os.path.dirname(__file__), '.hash_cache')
            os.makedirs(d, exist_ok=True)
            cls._cache_dir = d
        return cls._cache_dir

    def __init__(self, in_features, out_features, compression=0.5,
                 xi=False, bias=False, hash_seed=2, module_id=0, dtype=torch.bfloat16):
        super(HashedLinear, self).__init__()
        self.hash_seed = hash_seed
        self.module_id = module_id
        self.use_bias = bias
        self.xi = xi
        self.dtype = dtype
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Virtual size (uncompressed)
        self.size_w = in_features * out_features
        
        # Compressed size
        self.hsize_w = math.ceil(self.size_w * compression)
        
        # Actual trainable compressed weight (lora_ prefix for peft save compatibility)
        self.lora_h_weight = Parameter(torch.Tensor(self.hsize_w).to(dtype))
        
        # Bias (typically not used in LoRA A)
        if bias:
            self.h_bias = Parameter(torch.Tensor(out_features).to(dtype))
        else:
            self.register_parameter('h_bias', None)
        
        # Configure hash mapping
        self._hash_config()
        
        # Initialize parameters
        self.reset_parameters()
    
    def _hash_config(self):
        """
        Generate hash mapping with disk caching.
        First run computes and caches; subsequent runs load from cache instantly.
        """
        cache_key = (
            f"s{self.hash_seed}_o{self.out_features}_i{self.in_features}_h{self.hsize_w}_xi{self.xi}_m{self.module_id}"
        )
        cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:16]
        cache_file = os.path.join(self._get_cache_dir(), f'hash_{cache_hash}.pt')

        if os.path.exists(cache_file):
            try:
                cached = torch.load(cache_file, map_location='cpu')
                self.register_buffer('idxW', cached['idxW'], persistent=False)
                if self.xi and 'xiW' in cached:
                    self.register_buffer('xiW', cached['xiW'], persistent=False)
                else:
                    self.register_buffer('xiW', None, persistent=False)
                if HashedLinear._debug_counter < 3:
                    print(f"[HashedLinear] Layer #{HashedLinear._debug_counter}: loaded from cache ({cache_file})")
                    HashedLinear._debug_counter += 1
                return
            except Exception:
                pass

        idxW_tensor = self._hash_func(self.hsize_w, self.out_features, self.in_features, 'idxW')
        self.register_buffer('idxW', idxW_tensor, persistent=False)

        if self.xi:
            xi_raw = self._hash_func(2, self.out_features, self.in_features, 'xiW')
            xi_tensor = xi_raw.float().add(1).mul(2).add(-3).to(self.dtype)
            self.register_buffer('xiW', xi_tensor, persistent=False)
        else:
            self.register_buffer('xiW', None, persistent=False)

        try:
            cache_data = {'idxW': idxW_tensor}
            if self.xi and self.xiW is not None:
                cache_data['xiW'] = self.xiW.clone()
            tmp_file = cache_file + '.tmp'
            torch.save(cache_data, tmp_file)
            os.replace(tmp_file, cache_file)
        except Exception:
            pass

        if HashedLinear._debug_counter < 3:
            print(f"\n{'='*20} [HashedLinear Init] Layer #{HashedLinear._debug_counter} {'='*20}")
            print(
                f"  > Seed: {self.hash_seed}, module_id: {self.module_id}, "
                f"Shape: Out={self.out_features}, In={self.in_features}"
            )
            print(f"  > Compression: {self.hsize_w} / {self.size_w} ({self.hsize_w/self.size_w:.2%}), xi={self.xi}")
            print(f"  > idxW range: [{self.idxW.min()}, {self.idxW.max()}] (< {self.hsize_w})")
            print(f"{'='*60}\n")
            HashedLinear._debug_counter += 1
    
    def _hash_func(self, hN, size_out, size_in, extra_str=''):
        """
        Batch-optimized hash: builds flat list then reshapes to tensor,
        avoiding per-element tensor assignment overhead.
        """
        seed = self.hash_seed
        vals = []
        for i in range(size_out):
            for j in range(size_in):
                key = f'{i}_{j}{extra_str}_M{self.module_id}'
                vals.append(xxhash.xxh32(key, seed=seed).intdigest() % hN)
        return torch.LongTensor(vals).reshape(size_out, size_in)
    
    def reset_parameters(self):
        """
        Initialize compressed weights to match the statistics of a standard
        nn.Linear(in_features, out_features) with Kaiming Uniform init.

        CRITICAL: fan_in must be self.in_features (the virtual matrix's input
        dim), NOT hsize_w (the compressed storage size).  Using view(1, -1)
        would make fan_in = hsize_w, shrinking the init bound to ~50-56% of
        the correct value.
        """
        fan_in = self.in_features
        gain = init.calculate_gain('leaky_relu', math.sqrt(5))
        std = gain / math.sqrt(fan_in)
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            self.lora_h_weight.uniform_(-bound, bound)

        if self.use_bias:
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.h_bias, -bound, bound)
    
    def forward(self, x):
        """
        Forward pass: reconstruct virtual weight matrix and perform linear transformation.
        
        Args:
            x: Input tensor of shape (batch, in_features)
            
        Returns:
            output: Output tensor of shape (batch, out_features)
        """
        # Reconstruct virtual weight matrix using advanced indexing
        # self.lora_h_weight[self.idxW] creates a (out_features, in_features) matrix
        # by gathering values from compressed lora_h_weight according to idxW
        weight = self.lora_h_weight[self.idxW]
        
        # Apply sign hashing if enabled
        if self.xi and self.xiW is not None:
            weight = weight * self.xiW
        
        # Perform linear transformation: y = xW^T + b
        output = torch.nn.functional.linear(x, weight, self.h_bias)
        
        return output
    
    def extra_repr(self):
        """String representation for debugging."""
        return 'in_features={}, out_features={}, compression={:.2%}, xi={}, bias={}, module_id={}'.format(
            self.in_features, self.out_features,
            self.hsize_w / self.size_w,
            self.xi, self.use_bias, self.module_id
        )
    
    def reconstruct_full_lora_A(self):
        """
        Reconstruct full LoRA A matrix from compressed w weights.
        Uses the same logic as forward() to rebuild the virtual weight matrix.
        
        Returns:
            torch.Tensor: Full LoRA A matrix of shape (out_features, in_features)
        """
        weight = self.lora_h_weight[self.idxW]
        if self.xi and self.xiW is not None:
            weight = weight * self.xiW
        return weight.detach().clone()

    def get_compression_stats(self):
        """
        Get compression statistics.
        
        Returns:
            dict: Statistics including virtual size, compressed size, and compression ratio
        """
        return {
            'virtual_params': self.size_w,
            'compressed_params': self.hsize_w,
            'compression_ratio': self.hsize_w / self.size_w,
            'params_saved': self.size_w - self.hsize_w,
            'savings_percent': (1 - self.hsize_w / self.size_w) * 100
        }
