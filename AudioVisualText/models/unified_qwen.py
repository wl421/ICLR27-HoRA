import json
import torch
from torch import nn
from typing import Optional, List, Tuple
from transformers import AutoModelForCausalLM, Qwen2Config, AutoConfig
from models.modeling_qwen2 import Qwen2ForCausalLM, Qwen2Model
from models.unified_arch import UnifiedMetaModel, UnifiedMetaForCausalLM


class UnifiedConfig(Qwen2Config):
    model_type = "unified_llm"


class UnifiedModel(UnifiedMetaModel, Qwen2Model):
    config_class = UnifiedConfig

    def __init__(self, config: Qwen2Config, **kwargs):
        super(UnifiedModel, self).__init__(config, **kwargs)
        self.config = config


class UnifiedForCausalLM(Qwen2ForCausalLM, UnifiedMetaForCausalLM):
    config_class = UnifiedConfig

    def __init__(self, config: Qwen2Config, **kwargs):
        super().__init__(config)
        self.config = config
        self.model = UnifiedModel(config, **kwargs)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_model(self) -> UnifiedModel:
        return self.model

    def forward(
        self,
        batch_input_ids = None,
        batch_labels = None,
        batch_X_modals = None,
        batch_task_names = None,
        # used for inference
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs
    ):

        if input_ids is not None and input_ids.shape[1]==1:
            inputs_embeds = self.get_model().embed_tokens(input_ids)
            input_ids = None

        elif inputs_embeds is None and batch_input_ids is not None:
            inputs = self.prepare_multimodal_inputs(
                batch_input_ids=batch_input_ids,
                batch_labels=batch_labels,
                batch_X_modals=batch_X_modals,
            )
            input_ids = inputs['input_ids']
            inputs_embeds = inputs['inputs_embeds']
            attention_mask = inputs['attention_mask']
            labels = inputs['labels']
            position_ids = inputs['position_ids']
        if (
            not isinstance(inputs_embeds, list)
            and inputs_embeds is not None
            and getattr(self, '_generate_modality_masks', None) is not None
        ):
            inputs_embeds = [inputs_embeds] + self._generate_modality_masks
            self._generate_modality_masks = None

        output = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        return output

    @torch.no_grad()
    def generate(
        self,
        batch_input_ids,
        batch_labels,
        batch_X_modals,
        batch_task_names,
        **kwargs
    ):
        inputs = self.prepare_multimodal_inputs(
            batch_input_ids=batch_input_ids,
            batch_labels=batch_labels,
            batch_X_modals=batch_X_modals,
        )
        inputs_embeds = inputs['inputs_embeds']


        # return super().generate(
        #     inputs_embeds=inputs_embeds,
        #     output_hidden_states=False,
        #     return_dict_in_generate=False,
        #     **kwargs
        # )
        if isinstance(inputs_embeds, list):
            self._generate_modality_masks = inputs_embeds[1:]
            inputs_embeds_tensor = inputs_embeds[0]
        else:
            self._generate_modality_masks = None
            inputs_embeds_tensor = inputs_embeds
        try:
            return super().generate(
                inputs_embeds=inputs_embeds_tensor,
                output_hidden_states=False,
                return_dict_in_generate=False,
                **kwargs
            )
        finally:
            self._generate_modality_masks = None

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        _inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            _inputs['images'] = images
        return _inputs

    @property
    def device(self):
        return list(self.parameters())[0].device


AutoConfig.register("unified_llm", UnifiedConfig)
AutoModelForCausalLM.register(UnifiedConfig, UnifiedForCausalLM)
