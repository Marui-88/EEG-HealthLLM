# Modified from LLaVA: https://github.com/haotian-liu/LLaVA.git
#
#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         Phi3Model, Phi3Config, Phi3ForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaPhiConfig(Phi3Config):
    model_type = "llava_phi"

    def __init__(self, **kwargs):
        eeg_global_mode = kwargs.pop("eeg_global_mode", "seq_only")
        eeg_global_feat_dim = kwargs.pop("eeg_global_feat_dim", 80)
        super().__init__(**kwargs)
        self.eeg_global_mode = eeg_global_mode
        self.eeg_global_feat_dim = eeg_global_feat_dim


class LlavaPhiModel(LlavaMetaModel, Phi3Model):
    config_class = LlavaPhiConfig

    def __init__(self, config: Phi3Config):
        super(LlavaPhiModel, self).__init__(config)


class LlavaPhiForCausalLM(Phi3ForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaPhiConfig

    def __init__(self, config):
        super(Phi3ForCausalLM, self).__init__(config)
        self.model = LlavaPhiModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def _get_initial_cache_position(self, input_ids, model_kwargs):
        """
        Transformers>=4.46  merge kwargs  ``inputs_embeds``  None, 
         ``GenerationMixin._get_initial_cache_position`` .
         generate  `_mm_prefill_embeds` .
        """
        mk = dict(model_kwargs)
        emb = getattr(self, "_mm_prefill_embeds", None)
        if emb is not None:
            mk["inputs_embeds"] = emb
        elif mk.get("inputs_embeds") is None:
            mk.pop("inputs_embeds", None)
        return super()._get_initial_cache_position(input_ids, mk)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        eegs: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            #  prefill( past) <image>/<eeg>  inputs_embeds,  input_ids  None( prepare ).
            # decode (past_key_values ); embed_tokens  input_ids  Phi3, 
            # " input_ids  inputs_embeds ".
            if past_key_values is None:
                (
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    inputs_embeds,
                    labels,
                ) = self.prepare_inputs_labels_for_multimodal(
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    labels,
                    images,
                    image_sizes,
                    eegs,
                )
                if inputs_embeds is not None:
                    self._last_llava_prefill_seq_len = int(inputs_embeds.shape[1])

        # transformers>=4.43 generate  logits_to_keep / num_logits_to_keep;
        #  None, Phi3 lm_head  `hidden_states[:, -num_logits_to_keep:, :]`  None .
        fwd_kw = dict(kwargs)
        for _k in ("num_logits_to_keep", "logits_to_keep"):
            if fwd_kw.get(_k) is None:
                fwd_kw.pop(_k, None)

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **fwd_kw,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        eegs = kwargs.pop("eegs", None)
        # : prefill  inputs_embeds.shape[1],  tokenizer  input_ids .
        self._last_llava_prefill_seq_len = None
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None or eegs is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes,
                eegs,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        self._last_llava_prefill_seq_len = int(inputs_embeds.shape[1])

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        eegs = kwargs.pop("eegs", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        #  prefill ;generate  eegs/images  forward.
        if past_key_values is None:
            if images is not None:
                inputs["images"] = images
            if image_sizes is not None:
                inputs["image_sizes"] = image_sizes
            if eegs is not None:
                inputs["eegs"] = eegs
        return inputs


AutoConfig.register("llava_phi", LlavaPhiConfig)
AutoModelForCausalLM.register(LlavaPhiConfig, LlavaPhiForCausalLM)
