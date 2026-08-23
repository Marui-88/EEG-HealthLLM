# Modified from LLaVA: https://github.com/haotian-liu/LLaVA.git
#
# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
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

import glob
import os, sys
import random
from collections import defaultdict

_TRAIN_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _TRAIN_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_SCRIPT_DIR)
from patch_llava_arch import bootstrap_unified_llava

bootstrap_unified_llava()

import copy
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List

import numpy as np
import torch
import torch.nn.functional as F

import transformers
import tokenizers
from transformers import TrainerCallback

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from torch.utils.data import Dataset
from llava.train.llava_trainer import LLaVATrainer


from llava import conversation as conversation_lib
from llava.model import *
from llava.mm_utils import tokenizer_image_token, tokenizer_eeg_token
from llava.model.language_model.llava_phi3 import LlavaPhiForCausalLM, LlavaPhiConfig

from PIL import Image

try:
    import wandb
except ImportError:
    wandb = None

import fs
import pickle

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


from packaging import version
IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse('0.14')


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)   # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default='flat')
    mm_vision_select_feature: Optional[str] = field(default="patch")
    eeg_enabled: bool = field(default=False)
    eeg_manifest_path: Optional[str] = field(default=None)
    eeg_encoder_checkpoint: Optional[str] = field(default=None)
    eeg_global_mode: str = field(
        default="seq_only",
        metadata={
            "help": "Stage1.5:seq_only= soft tokens;global_only= pooled feat->1 token;"
            "global_plus_seq= token +  tokens( B)."
        },
    )
    eeg_warm_start_hf_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": " model*.safetensors  HF ; initialize_eeg_modules  "
            "eeg_encoder / eeg_projector / global_eeg_projector weightsEnglish(Stage2  Stage1.5 )."
        },
    )
    eeg_routes_config: Optional[str] = field(
        default=None,
        metadata={"help": "unified  JSON( data/unified_routes.json)."},
    )
    unified_eeg_lora: bool = field(
        default=False,
        metadata={"help": " A: EEGEncoder+projector +  Phi LoRA; task-specific LoRA."},
    )
    unified_lora_init_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": "unified : PEFT adapter ( adapter_config.json), "
            " --lora_weight_path ."
        },
    )


@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = 'square'
    eeg_json_base_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Override directory for resolving relative `eeg` paths in JSON (default: JSON file directory)."},
    )
    eeg_route_insert_lens: Optional[Dict[str, int]] = field(
        default=None,
        metadata={"help": "route -> eeg_insert_len(global+seq); unified_routes.json ."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    eeg_projector_only: bool = field(
        default=False,
        metadata={"help": "Train only modules whose name contains `eeg_projector` (freeze backbone, LoRA, vision)."},
    )
    eeg_log_trainable_names: bool = field(
        default=False,
        metadata={
            "help": "Print every parameter name with requires_grad=True before training (recommended before first full run)."
        },
    )
    eeg_debug_first_batch: bool = field(
        default=False,
        metadata={
            "help": "After first compute_loss, print multimodal inputs_embeds/mm_labels shapes and valid-token preview."
        },
    )
    eeg_stage2: bool = field(
        default=False,
        metadata={
            "help": "Stage2: eeg_enabled + lora_enable  eeg_projector, global_eeg_projector  LoRA;"
            " EEGEncoder, Phi , mm_projector, vision. --lora_weight_path  com_hlora_weights.bin;"
            " eeg_com_lora_weights.bin( LoRA weightsEnglish)."
        },
    )
    eeg_stage2_freeze_projectors: bool = field(
        default=False,
        metadata={
            "help": " eeg_stage2 : eeg_projector / global_eeg_projector,  LoRA(Stage1 )."
        },
    )
    unified_lora_weights_name: str = field(
        default="unified_eeg_lora_weights.bin",
        metadata={"help": "unified  LoRA weightsEnglish."},
    )
    task_balance_sampler: bool = field(
        default=False,
        metadata={"help": "unified : epoch  route  batch (GAD7/PHQ9 1:1)."},
    )
    task_balance_batches_per_route: int = field(
        default=0,
        metadata={"help": " route  epoch batch ;0= min(floor(n/batch_size))."},
    )
    task_balance_anchor_route: Optional[str] = field(
        default=None,
        metadata={
            "help": "task_balance  route ( mumtaz=5491), anchor , ."
        },
    )
    task_balance_route_weights: Optional[str] = field(
        default=None,
        metadata={
            "help": 'JSON: route  anchor ,  {"mumtaz":0.8,"epilepsy":1.3,"gad7":1.5,"phq9":1.0}.'
        },
    )
    route_class_balance: Optional[str] = field(
        default=None,
        metadata={
            "help": 'JSON:route ,  {"gad7":{"no_yes_ratio":1.2}}  no:yes=1.2:1.'
        },
    )


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler', 'eeg_encoder', 'eeg_projector', 'global_eeg_projector', 'eeg_routes']
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def _load_hf_eeg_submodules_into_meta(meta: torch.nn.Module, hf_dir: str) -> int:
    """ Stage1/1.5  HF  eeg_encoder / eeg_projector / global_eeg_projector  LlavaPhiModel(meta)."""
    from safetensors.torch import load_file

    if not hf_dir or not os.path.isdir(hf_dir):
        raise FileNotFoundError(f"eeg_warm_start_hf_dir : {hf_dir!r}")
    merged: dict = {}
    for path in sorted(glob.glob(os.path.join(hf_dir, "model*.safetensors"))):
        if "index" in os.path.basename(path).lower():
            continue
        merged.update(load_file(path))
    if not merged:
        bin_path = os.path.join(hf_dir, "pytorch_model.bin")
        if os.path.isfile(bin_path):
            merged = torch.load(bin_path, map_location="cpu")
    if not merged:
        return 0

    sd = meta.state_dict()
    patch: dict = {}
    for k, v in merged.items():
        sub = None
        for pfx in ("model.eeg_encoder.", "model.eeg_projector.", "model.global_eeg_projector."):
            if k.startswith(pfx):
                sub = k[len("model.") :]
                break
        if sub is None or sub not in sd:
            continue
        if sd[sub].shape != v.shape:
            raise RuntimeError(
                f"EEG warm start : {sub}  ckpt={tuple(v.shape)}  model={tuple(sd[sub].shape)}"
            )
        dst = sd[sub]
        patch[sub] = v.to(device=dst.device, dtype=dst.dtype)
    if patch:
        meta.load_state_dict(patch, strict=False)
    return len(patch)


def load_lora_weights_if_needed(model, lora_weight_path: str, eeg_stage2: bool = False):
    if not lora_weight_path:
        rank0_print("[LoRA Init] skip: empty --lora_weight_path")
        return
    if eeg_stage2 and "com_hlora_weights" in os.path.basename(lora_weight_path):
        raise ValueError(
            "EEG Stage2 should not load original com_hlora_weights.bin via --lora_weight_path"
        )
    if not os.path.isfile(lora_weight_path):
        raise FileNotFoundError(f"--lora_weight_path not found: {lora_weight_path}")

    checkpoint = torch.load(lora_weight_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported LoRA checkpoint format: {type(checkpoint)}")

    checkpoint_keys = list(checkpoint.keys())
    rank0_print(
        f"[LoRA Init] checkpoint_keys={len(checkpoint_keys)} "
        f"preview={checkpoint_keys[:5]}"
    )

    incompatible = model.load_state_dict(checkpoint, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []))
    unexpected = list(getattr(incompatible, "unexpected_keys", []))
    lora_missing = [k for k in missing if "lora_" in k]
    lora_unexpected = [k for k in unexpected if "lora_" in k]
    loaded = max(len(checkpoint_keys) - len(unexpected), 0)

    rank0_print(
        f"[LoRA Init] loaded={loaded} missing={len(missing)} unexpected={len(unexpected)} "
        f"lora_missing={len(lora_missing)} lora_unexpected={len(lora_unexpected)}"
    )
    if loaded == 0:
        raise RuntimeError(f"LoRA checkpoint loaded 0 tensors from {lora_weight_path}")


def log_trainable_parameters(model):
    total = 0
    trainable = 0
    lora_trainable = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            if "lora_" in name:
                lora_trainable += n
    rank0_print(
        f"[Trainable] total={total} trainable={trainable} lora_trainable={lora_trainable}"
    )


def log_trainable_parameter_names(model):
    """Print each trainable parameter name (sanity check for eeg_projector-only runs)."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    rank0_print(f"[Trainable names] count={len(names)}")
    for n in names[:200]:
        rank0_print(f"  {n}")
    if len(names) > 200:
        rank0_print(f"  ... and {len(names) - 200} more")


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        keys_to_match = ['mm_projector']
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(['embed_tokens', 'embed_in'])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
        trainer.model.config.save_pretrained(output_dir)

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(weight_to_save, os.path.join(mm_projector_folder, f'{current_folder}.bin'))
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx+2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def preprocess_multimodal(
    sources: Sequence[str],
    data_args: DataArguments
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence['value']:
                sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '').strip()
                sentence['value'] = DEFAULT_IMAGE_TOKEN + '\n' + sentence['value']
                sentence['value'] = sentence['value'].strip()
                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence['value'] = sentence['value'].replace(DEFAULT_IMAGE_TOKEN, '<Image>' + DEFAULT_IMAGE_TOKEN + '</Image>')
            replace_token = DEFAULT_IMAGE_TOKEN
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources


def preprocess_llama_2(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    elif has_eeg:
        input_ids = torch.stack([tokenizer_eeg_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2

    # Mask targets
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            if i != 0 and not tokenizer.legacy and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len -= 1
                instruction_len -= 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_mpt(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])] # system + user + gpt
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 1
            elif has_eeg:
                round_len = len(tokenizer_eeg_token(rou, tokenizer))
                instruction_len = len(tokenizer_eeg_token(parts[0], tokenizer)) - 1
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 1

            if i != 0 and getattr(tokenizer, 'legacy', False) and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len += 1
                instruction_len += 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_phi3(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    has_eeg: bool = False,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_image:
        input_ids = torch.stack([tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    elif has_eeg:
        input_ids = torch.stack([tokenizer_eeg_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])]  # system + user + gpt
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 1
            elif has_eeg:
                round_len = len(tokenizer_eeg_token(rou, tokenizer))
                instruction_len = len(tokenizer_eeg_token(parts[0], tokenizer)) - 1
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 1

            if i == 0:
                round_len += 1
                instruction_len += 1
            else:
                round_len -= 1
                instruction_len -= 2

            if i != 0 and getattr(tokenizer, 'legacy', False) and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len += 1
                instruction_len += 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )


def preprocess_plain(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        assert len(source) == 2
        assert DEFAULT_IMAGE_TOKEN in source[0]['value']
        source[0]['value'] = DEFAULT_IMAGE_TOKEN
        conversation = source[0]['value'] + source[1]['value'] + conversation_lib.default_conversation.sep
        conversations.append(conversation)
    # tokenize conversations
    input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        tokenized_len = len(tokenizer_image_token(source[0]['value'], tokenizer))
        target[:tokenized_len] = IGNORE_INDEX

    return dict(input_ids=input_ids, labels=targets)


def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    has_eeg: bool = False,
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.PLAIN:
        return preprocess_plain(sources, tokenizer)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.LLAMA_2:
        return preprocess_llama_2(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version.startswith("v1"):
        return preprocess_v1(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version == "mpt":
        return preprocess_mpt(sources, tokenizer, has_image=has_image)
    if conversation_lib.default_conversation.version == "phi3":
        return preprocess_phi3(sources, tokenizer, has_image=has_image, has_eeg=has_eeg)
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [tokenizer_image_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


def _eeg_insert_len_for_sample(sample: dict, data_args: DataArguments) -> int:
    if sample.get("eeg_insert_len") is not None:
        return int(sample["eeg_insert_len"])
    route = sample.get("route")
    meta = getattr(data_args, "eeg_route_insert_lens", None) or {}
    if route and route in meta:
        return int(meta[route])
    if "eeg" in sample or sample.get("modality") == "eeg":
        return 186
    return 0


def _parse_sampler_json_map(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    return json.loads(text)


class RouteGroupedBatchSampler:
    """ batch  EEG route( batch). task_balance: epoch  route batch ."""

    def __init__(
        self,
        dataset: "LazySupervisedDataset",
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        task_balance: bool = False,
        batches_per_route: int = 0,
        anchor_route: Optional[str] = None,
        route_weights: Optional[dict] = None,
        route_class_balance: Optional[dict] = None,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.task_balance = task_balance
        self.batches_per_route = int(batches_per_route or 0)
        self.anchor_route = (anchor_route or "").strip() or None
        self.route_weights = route_weights or {}
        self.route_class_balance = route_class_balance or {}
        self._rows = dataset.list_data_dict
        self.epoch = 0
        self._by_route = defaultdict(list)
        for i, row in enumerate(self._rows):
            self._by_route[row.get("route", "__default__")].append(i)
        self.batches = self._build_batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.batches = self._build_batches()

    def _target_batches_per_route(self) -> int:
        if self.batches_per_route > 0:
            return self.batches_per_route
        if not self._by_route:
            return 0
        return min(len(idxs) // self.batch_size for idxs in self._by_route.values() if idxs)

    def _select_indices(self, indices: List[int], need: int, rng: random.Random) -> List[int]:
        pool = list(indices)
        rng.shuffle(pool)
        if len(pool) >= need:
            return pool[:need]
        extra = need - len(pool)
        return pool + [rng.choice(pool) for _ in range(extra)]

    def _label_of(self, idx: int) -> int:
        row = self._rows[idx]
        label = row.get("label")
        if label is None:
            for c in row.get("conversations", []):
                if c.get("from") == "gpt":
                    v = str(c.get("value", "")).strip().lower()
                    if v in ("yes", "no"):
                        label = 1 if v == "yes" else 0
                    break
        return int(label) if label is not None else 0

    def _select_indices_class_balanced(
        self,
        indices: List[int],
        need: int,
        rng: random.Random,
        no_yes_ratio: float,
    ) -> List[int]:
        yes_idx = [i for i in indices if self._label_of(i) == 1]
        no_idx = [i for i in indices if self._label_of(i) == 0]
        if not yes_idx or not no_idx:
            return self._select_indices(indices, need, rng)
        ratio = max(float(no_yes_ratio), 0.0)
        yes_n = max(1, int(round(need / (1.0 + ratio))))
        no_n = need - yes_n
        picked = self._select_indices(yes_idx, yes_n, rng) + self._select_indices(no_idx, no_n, rng)
        rng.shuffle(picked)
        return picked

    def _pick_route_indices(self, route: str, need: int, rng: random.Random) -> List[int]:
        pool = self._by_route[route]
        class_cfg = self.route_class_balance.get(route) or {}
        no_yes_ratio = class_cfg.get("no_yes_ratio")
        if no_yes_ratio is not None:
            return self._select_indices_class_balanced(pool, need, rng, float(no_yes_ratio))
        if route == self.anchor_route and not self.route_weights:
            picked = list(pool)
            rng.shuffle(picked)
            return picked[:need] if len(picked) >= need else self._select_indices(pool, need, rng)
        return self._select_indices(pool, need, rng)

    def _route_target_samples(self, base_need: int, route: str) -> int:
        weight = float(self.route_weights.get(route, 1.0)) if self.route_weights else 1.0
        if weight <= 0:
            return 0
        return max(self.batch_size, int(round(base_need * weight)))

    def _build_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: List[List[int]] = []
        if self.task_balance and self.anchor_route:
            if self.anchor_route not in self._by_route:
                raise RuntimeError(
                    f"task_balance_anchor_route={self.anchor_route!r} not in "
                    f"{sorted(self._by_route.keys())}"
                )
            base_need = len(self._by_route[self.anchor_route])
            if base_need <= 0:
                raise RuntimeError(f"anchor route {self.anchor_route!r} has no samples")
            per_route_need = {
                route: self._route_target_samples(base_need, route)
                for route in self._by_route.keys()
            }
            for route in sorted(self._by_route.keys()):
                need = per_route_need[route]
                if need <= 0:
                    continue
                picked = self._pick_route_indices(route, need, rng)
                for j in range(0, len(picked), self.batch_size):
                    chunk = picked[j : j + self.batch_size]
                    if chunk:
                        batches.append(chunk)
            if self.route_weights or self.route_class_balance:
                detail = ", ".join(
                    f"{r}={per_route_need[r]}({len(self._by_route[r])}raw)"
                    for r in sorted(self._by_route.keys())
                )
                rank0_print(
                    f"[sampler] task_balance=weighted anchor={self.anchor_route} base={base_need} "
                    f"weights={self.route_weights or {}} class_balance={self.route_class_balance or {}} "
                    f"per_route=[{detail}] steps_per_epoch={len(batches)}"
                )
            else:
                need = base_need
                target_batches = (need + self.batch_size - 1) // self.batch_size
                rank0_print(
                    f"[sampler] task_balance=True anchor_route={self.anchor_route} "
                    f"samples_per_route={need} batches_per_route={target_batches} "
                    f"steps_per_epoch={len(batches)} routes={sorted(self._by_route.keys())}"
                )
        elif self.task_balance:
            target_batches = self._target_batches_per_route()
            if target_batches <= 0:
                raise RuntimeError("task_balance enabled but no full batch available for any route")
            need = target_batches * self.batch_size
            for route in sorted(self._by_route.keys()):
                picked = self._select_indices(self._by_route[route], need, rng)
                for j in range(0, need, self.batch_size):
                    chunk = picked[j : j + self.batch_size]
                    if chunk:
                        batches.append(chunk)
            rank0_print(
                f"[sampler] task_balance=True batches_per_route={target_batches} "
                f"steps_per_epoch={len(batches)} routes={sorted(self._by_route.keys())}"
            )
        else:
            for _, indices in self._by_route.items():
                idx = list(indices)
                if self.shuffle:
                    rng.shuffle(idx)
                for j in range(0, len(idx), self.batch_size):
                    chunk = idx[j : j + self.batch_size]
                    if chunk:
                        batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str,
                 tokenizer: transformers.PreTrainedTokenizer,
                 data_args: DataArguments):
        super(LazySupervisedDataset, self).__init__()
        list_data_dict = list_data_dict = fs.read_json(data_path)

        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if 'image' in sample else 0
            eeg_tokens = _eeg_insert_len_for_sample(sample, self.data_args)
            length_list.append(sum(len(conv['value'].split()) for conv in sample['conversations']) + img_tokens + eeg_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv['value'].split()) for conv in sample['conversations'])
            cur_len = cur_len if ('image' in sample or 'eeg' in sample or sample.get('modality') == 'eeg') else -cur_len
            length_list.append(cur_len)
        return length_list

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
        row = self.list_data_dict[i]
        has_eeg_sample = 'eeg' in row or row.get('modality') == 'eeg'

        if 'image' in sources[0]:
            image_file = self.list_data_dict[i]['image']
            image_folder = self.data_args.image_folder
            processor = self.data_args.image_processor
            try:
                image = Image.open(fs.read(os.path.join(image_folder, image_file))).convert('RGB')
            except Exception as e:
                image = Image.new('RGB', (256, 256), (0, 0, 0))
            if self.data_args.image_aspect_ratio == 'pad':
                def expand2square(pil_img, background_color):
                    width, height = pil_img.size
                    if width == height:
                        return pil_img
                    elif width > height:
                        result = Image.new(pil_img.mode, (width, width), background_color)
                        result.paste(pil_img, (0, (width - height) // 2))
                        return result
                    else:
                        result = Image.new(pil_img.mode, (height, height), background_color)
                        result.paste(pil_img, ((height - width) // 2, 0))
                        return result
                image = expand2square(image, tuple(int(x*255) for x in processor.image_mean))
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            else:
                image = processor.preprocess(image, return_tensors='pt')['pixel_values'][0]
            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]),
                self.data_args)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])

        if has_eeg_sample:
            json_dir = self.data_args.eeg_json_base_dir or os.path.dirname(os.path.abspath(self.data_args.data_path))
            rel = row['eeg']
            route = row.get("route")
            routes_manifest = getattr(self.data_args, "eeg_routes_manifest", None) or {}
            manifest_path = routes_manifest.get(route) if route else None
            if rel.startswith("pkl:"):
                from eeg_io_utils import load_eeg_tensor
                if not manifest_path:
                    raise ValueError(f"pkl  route manifest: {rel!r} route={route!r}")
                eeg_tensor = load_eeg_tensor(
                    self.data_args.data_path,
                    rel,
                    manifest_path=manifest_path,
                    json_base_dir=json_dir,
                )
            else:
                npy_path = rel if os.path.isabs(rel) else os.path.join(json_dir, rel)
                arr = np.load(npy_path)
                if arr.ndim != 2:
                    raise ValueError(f"EEG npy must be [C,T], got {arr.shape} ({npy_path})")
                eeg_tensor = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)

        data_dict = preprocess(
            sources,
            self.tokenizer,
            has_image=('image' in self.list_data_dict[i]),
            has_eeg=has_eeg_sample)
        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0],
                             labels=data_dict["labels"][0])
        data_dict["sample_weight"] = float(self.list_data_dict[i].get("sample_weight", 1.0))

        # image exist in the data
        if 'image' in self.list_data_dict[i]:
            data_dict['image'] = image
        elif self.data_args.is_multimodal:
            # image does not exist in the data, but the model is multimodal
            crop_size = self.data_args.image_processor.crop_size
            data_dict['image'] = torch.zeros(3, crop_size['height'], crop_size['width'])
        if has_eeg_sample:
            data_dict['eeg'] = eeg_tensor
        if row.get("route"):
            data_dict["route"] = row["route"]
        return data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances]
                                  for key in ("input_ids", "labels"))
        sample_weight = torch.tensor(
            [float(instance.get("sample_weight", 1.0)) for instance in instances],
            dtype=torch.float32,
        )
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels,
                                                 batch_first=True,
                                                 padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, :self.tokenizer.model_max_length]
        labels = labels[:, :self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
            sample_weight=sample_weight,
        )

        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]
            if all(x is not None and x.shape == images[0].shape for x in images):
                batch['images'] = torch.stack(images)
            else:
                batch['images'] = images

        if any(inst.get('eeg') is not None for inst in instances):
            if not all(inst.get('eeg') is not None for inst in instances):
                raise ValueError("Mixed batches with and without EEG are not supported in this collator.")
            eeg_list = [instance['eeg'] for instance in instances]
            if all(x.shape == eeg_list[0].shape for x in eeg_list):
                batch['eegs'] = torch.stack(eeg_list, dim=0)
            else:
                batch['eegs'] = eeg_list

        routes = [inst.get("route") for inst in instances if inst.get("route")]
        if routes:
            if len(set(routes)) > 1:
                raise ValueError(f"Mixed EEG routes in one batch: {sorted(set(routes))}")
            batch["eeg_route"] = routes[0]

        return batch


class RouteSamplerEpochCallback(TrainerCallback):
    """task_balance  epoch  subsample  route."""

    def on_epoch_begin(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer")
        if trainer is None:
            return
        sampler = getattr(trainer, "_route_batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(int(state.epoch))


class WeightedLLaVATrainer(LLaVATrainer):
    """LLaVA trainer with multimodal-aligned manual CE and optional sample_weight."""

    @staticmethod
    def _set_active_eeg_route(model, eeg_route: Optional[str]):
        if not eeg_route:
            return
        model_ref = getattr(model, "module", model)
        meta = model_ref.get_model()
        meta._active_eeg_route = eeg_route

    @staticmethod
    def _prepare_multimodal_labels_for_logits(model, inputs):
        labels = inputs.get("labels", None)
        if labels is None:
            return None

        model_ref = getattr(model, "module", model)
        WeightedLLaVATrainer._set_active_eeg_route(model, inputs.get("eeg_route"))
        prepare_fn = getattr(model_ref, "prepare_inputs_labels_for_multimodal", None)
        if prepare_fn is None:
            return labels

        with torch.no_grad():
            _, _, _, _, _, mm_labels = prepare_fn(
                inputs.get("input_ids", None),
                inputs.get("position_ids", None),
                inputs.get("attention_mask", None),
                inputs.get("past_key_values", None),
                labels,
                inputs.get("images", None),
                inputs.get("image_sizes", None),
                inputs.get("eegs", None),
            )
        return mm_labels if mm_labels is not None else labels

    def get_train_dataloader(self):
        if getattr(self.args, "unified_eeg_lora", False):
            from torch.utils.data import DataLoader

            sampler = RouteGroupedBatchSampler(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                shuffle=True,
                seed=int(getattr(self.args, "seed", 0) or 0),
                task_balance=bool(getattr(self.args, "task_balance_sampler", False)),
                batches_per_route=int(getattr(self.args, "task_balance_batches_per_route", 0) or 0),
                anchor_route=getattr(self.args, "task_balance_anchor_route", None),
                route_weights=_parse_sampler_json_map(
                    getattr(self.args, "task_balance_route_weights", None)
                ),
                route_class_balance=_parse_sampler_json_map(
                    getattr(self.args, "route_class_balance", None)
                ),
            )
            self._route_batch_sampler = sampler
            return DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )
        return super().get_train_dataloader()

    def _debug_eeg_first_batch(self, model, inputs):
        if getattr(self.args, "local_rank", -1) not in (-1, 0):
            return
        model_ref = getattr(model, "module", model)
        self._set_active_eeg_route(model, inputs.get("eeg_route"))
        prepare_fn = getattr(model_ref, "prepare_inputs_labels_for_multimodal", None)
        if prepare_fn is None:
            rank0_print("[EEG debug] prepare_inputs_labels_for_multimodal not found")
            return
        with torch.no_grad():
            _, pos, attn, _, inputs_embeds, mm_labels = prepare_fn(
                inputs.get("input_ids"),
                inputs.get("position_ids"),
                inputs.get("attention_mask"),
                inputs.get("past_key_values"),
                inputs.get("labels"),
                inputs.get("images"),
                inputs.get("image_sizes"),
                inputs.get("eegs"),
            )
        if inputs_embeds is None:
            rank0_print("[EEG debug] inputs_embeds is None (skipped multimodal expansion)")
            return
        rank0_print(f"[EEG debug] inputs_embeds: {tuple(inputs_embeds.shape)} dtype={inputs_embeds.dtype}")
        rank0_print(f"[EEG debug] mm_labels:     {tuple(mm_labels.shape)} dtype={mm_labels.dtype}")
        if attn is not None:
            rank0_print(f"[EEG debug] attention_mask:{tuple(attn.shape)}")
        valid_total = (mm_labels != IGNORE_INDEX).sum().item()
        rank0_print(f"[EEG debug] valid label tokens (batch total): {valid_total}")
        row0 = mm_labels[0]
        ign = (row0 == IGNORE_INDEX).sum().item()
        rank0_print(f"[EEG debug] sample0 IGNORE_INDEX positions: {ign} / {row0.numel()}")
        idx = torch.where(row0 != IGNORE_INDEX)[0]
        if idx.numel() > 0:
            ids = row0[idx].tolist()
            preview = self.tokenizer.decode(ids, skip_special_tokens=False)
            rank0_print(f"[EEG debug] sample0 answer preview: {preview[:240]!r}")
        else:
            rank0_print("[EEG debug] WARNING: sample0 has no supervised tokens (valid=0)")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if getattr(self.args, "eeg_debug_first_batch", False) and not getattr(
            self, "_eeg_first_batch_debug_logged", False
        ):
            self._eeg_first_batch_debug_logged = True
            self._debug_eeg_first_batch(model, inputs)

        model_inputs = dict(inputs)
        weights = model_inputs.pop("sample_weight", None)
        eeg_route = model_inputs.pop("eeg_route", None)
        self._set_active_eeg_route(model, eeg_route)

        outputs = model(**model_inputs)
        logits = outputs.logits if isinstance(outputs, dict) else outputs.logits

        aligned_labels = self._prepare_multimodal_labels_for_logits(model, inputs)
        if aligned_labels is None:
            raise RuntimeError("Aligned labels are required for manual CE training.")

        aligned_labels = aligned_labels.to(device=logits.device)
        if aligned_labels.size(1) != logits.size(1):
            raise RuntimeError(
                f"Manual CE label/logits mismatch: labels_seq={aligned_labels.size(1)} "
                f"logits_seq={logits.size(1)}"
            )

        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = aligned_labels[..., 1:].contiguous()
        valid_mask = shift_labels.ne(IGNORE_INDEX)

        safe_labels = shift_labels.masked_fill(~valid_mask, 0)
        token_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            safe_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size(0), shift_labels.size(1))

        valid_mask_f = valid_mask.to(token_losses.dtype)
        valid_token_counts = valid_mask_f.sum(dim=1).clamp_min(1.0)
        sample_losses = (token_losses * valid_mask_f).sum(dim=1) / valid_token_counts

        if weights is None:
            weights = torch.ones_like(sample_losses)
        else:
            weights = weights.to(device=sample_losses.device, dtype=sample_losses.dtype)
        weights = torch.clamp(weights, min=0.0)

        weight_sum = weights.sum().clamp_min(1e-12)
        loss = (sample_losses * weights).sum() / weight_sum

        return (loss, outputs) if return_outputs else loss


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer,
                                data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(tokenizer=tokenizer,
                                data_path=data_args.data_path,
                                data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset,
                eval_dataset=None,
                data_collator=data_collator)


def train(attn_implementation=None):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    if model_args.unified_eeg_lora:
        training_args.unified_eeg_lora = True
        if training_args.lora_weight_path:
            raise ValueError("unified_eeg_lora: do not set --lora_weight_path (task-specific LoRA forbidden)")
    local_rank = training_args.local_rank
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))

    bnb_model_from_pretrained_args = {}

    model = LlavaPhiForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        **bnb_model_from_pretrained_args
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
        from llava.peft import LoraConfig, TaskType, get_peft_model, PeftModel, get_peft_model_state_dict
        from llava.peft.tuners.lora import LoraLayer
        # from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
            lora_nums=4
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        init_dir = (model_args.unified_lora_init_dir or "").strip()
        if model_args.unified_eeg_lora and init_dir:
            if training_args.lora_weight_path:
                raise ValueError("unified_lora_init_dir: do not set --lora_weight_path")
            if not os.path.isdir(init_dir) or not os.path.isfile(
                os.path.join(init_dir, "adapter_config.json")
            ):
                raise FileNotFoundError(
                    f"unified_lora_init_dir  PEFT : {init_dir}"
                )
            rank0_print(f"[LoRA Init] unified resume from PEFT dir: {init_dir}")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, init_dir, is_trainable=True)
        else:
            rank0_print("Adding LoRA adapters...")
            model = get_peft_model(model, lora_config)
            if not model_args.unified_eeg_lora:
                load_lora_weights_if_needed(
                    model,
                    training_args.lora_weight_path,
                    eeg_stage2=bool(getattr(training_args, "eeg_stage2", False)),
                )
            else:
                rank0_print("[LoRA Init] unified_eeg_lora: fresh LoRA (no unified_lora_init_dir)")


    if 'mpt' in model_args.model_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right"
        )
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif model_args.version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    if model_args.vision_tower is not None:
        model.get_model().initialize_vision_modules(
            model_args=model_args,
            fsdp=training_args.fsdp
        )
        
        vision_tower = model.get_vision_tower()
        vision_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

        data_args.image_processor = vision_tower.image_processor
        data_args.is_multimodal = True

        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.tokenizer_padding_side = tokenizer.padding_side
        model.config.tokenizer_model_max_length = tokenizer.model_max_length

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_projector_lr = training_args.mm_projector_lr
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    if model_args.unified_eeg_lora:
        if not model_args.eeg_routes_config:
            raise ValueError("unified_eeg_lora requires --eeg_routes_config")
        if not training_args.lora_enable:
            raise ValueError("unified_eeg_lora requires --lora_enable true")
        with open(model_args.eeg_routes_config, "r", encoding="utf-8") as rf:
            routes_cfg = json.load(rf).get("routes") or {}
        routes_config_dir = os.path.dirname(os.path.abspath(model_args.eeg_routes_config))
        data_args.eeg_route_insert_lens = {
            k: int(v["eeg_insert_len"]) for k, v in routes_cfg.items()
        }
        data_args.eeg_routes_config = model_args.eeg_routes_config
        data_args.eeg_routes_manifest = {
            k: (
                v["manifest"]
                if os.path.isabs(v["manifest"])
                else os.path.normpath(os.path.join(routes_config_dir, v["manifest"]))
            )
            for k, v in routes_cfg.items()
        }
        model.get_model().initialize_eeg_routes(model_args.eeg_routes_config)
        dev = training_args.device
        dt = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else torch.float32)
        for route_name, route_mod in model.get_model().eeg_routes.items():
            route_mod.to(device=dev, dtype=dt)
            rank0_print(f"[Unified EEG] route={route_name} on {dev} dtype={dt}")
        rank0_print(
            "[Unified EEG] train LoRA only; freeze Phi backbone + all route EEGEncoder/projectors"
        )
        for n, p in model.named_parameters():
            p.requires_grad = "lora_" in n
    elif model_args.eeg_enabled:
        if not model_args.eeg_manifest_path or not model_args.eeg_encoder_checkpoint:
            raise ValueError("eeg_enabled requires --eeg_manifest_path and --eeg_encoder_checkpoint")
        ws = getattr(model_args, "eeg_warm_start_hf_dir", None)
        if ws:
            ws = str(ws).strip()
        hint_dir = ws if (ws and os.path.isdir(ws)) else None
        if ws and not hint_dir:
            rank0_print(f"[EEG][WARN] eeg_warm_start_hf_dir ,  projector shape hint: {ws!r}")
        incomp = model.get_model().initialize_eeg_modules(
            model_args.eeg_manifest_path,
            model_args.eeg_encoder_checkpoint,
            eeg_hf_shape_hint_dir=hint_dir,
        )
        rank0_print(f"[EEG] initialize_eeg_modules load_state_dict: {incomp}")
        rank0_print(f"[EEG] eeg_projector_mid_dim (after init)={getattr(model.config, 'eeg_projector_mid_dim', None)}")
        model.config.eeg_global_mode = model_args.eeg_global_mode
        rank0_print(f"[EEG] eeg_global_mode={model.config.eeg_global_mode}")
        dev = training_args.device
        dt = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else torch.float32)
        model.get_model().eeg_encoder.to(device=dev, dtype=dt)
        model.get_model().eeg_projector.to(device=dev, dtype=dt)
        model.get_model().global_eeg_projector.to(device=dev, dtype=dt)
        model.get_model().eeg_encoder.requires_grad_(False)
        model.get_model().eeg_projector.requires_grad_(True)
        model.get_model().global_eeg_projector.requires_grad_(True)
        if ws:
            n_ws = _load_hf_eeg_submodules_into_meta(model.get_model(), ws)
            rank0_print(f"[EEG] warm start from {ws}: loaded {n_ws} tensors into meta model")

        if getattr(training_args, "eeg_stage2", False):
            if not training_args.lora_enable:
                raise ValueError("eeg_stage2  --lora_enable true")
            freeze_proj = bool(getattr(training_args, "eeg_stage2_freeze_projectors", False))
            if freeze_proj:
                rank0_print(
                    "[EEG Stage2] train: LoRA only(eeg_projector / global_eeg_projector );"
                    "freeze: eeg_encoder, Phi , mm_projector, vision_tower, EEG projectors"
                )
            else:
                rank0_print(
                    "[EEG Stage2] train: eeg_projector + global_eeg_projector + LoRA; "
                    "freeze: eeg_encoder, Phi , mm_projector, vision_tower( com_hlora_weights.bin  lora_weight_path)"
                )
            for n, p in model.named_parameters():
                if "eeg_encoder" in n:
                    p.requires_grad = False
                elif "mm_projector" in n or "vision_tower" in n or "vision_resampler" in n:
                    p.requires_grad = False
                elif "eeg_projector" in n or "global_eeg_projector" in n:
                    p.requires_grad = not freeze_proj
                elif "lora_" in n:
                    p.requires_grad = True
                else:
                    p.requires_grad = False
        elif training_args.eeg_projector_only:
            for n, p in model.named_parameters():
                p.requires_grad = ("eeg_projector" in n) or ("global_eeg_projector" in n)

    data_module = make_supervised_data_module(tokenizer=tokenizer,
                                              data_args=data_args)
    log_trainable_parameters(model)
    if getattr(training_args, "eeg_log_trainable_names", False):
        log_trainable_parameter_names(model)

    trainer_kwargs = dict(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
    )
    if getattr(training_args, "unified_eeg_lora", False) and getattr(
        training_args, "task_balance_sampler", False
    ):
        trainer_kwargs["callbacks"] = [RouteSamplerEpochCallback()]
    trainer = WeightedLLaVATrainer(**trainer_kwargs)

    _resume_ckpts = list(pathlib.Path(training_args.output_dir).glob("checkpoint-*"))
    if _resume_ckpts:
        rank0_print(
            f"[Train] RESUME: output_dir  {len(_resume_ckpts)}  checkpoint-*, "
            f"resume_from_checkpoint=True -> {training_args.output_dir}"
        )
        trainer.train(resume_from_checkpoint=True)
    else:
        rank0_print(f"[Train] (output_dir  checkpoint-*)-> {training_args.output_dir}")
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), training_args.lora_bias
        )
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
            model.named_parameters()
        )
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
            if getattr(training_args, "unified_eeg_lora", False):
                unified_path = os.path.join(
                    training_args.output_dir, training_args.unified_lora_weights_name
                )
                torch.save(state_dict, unified_path)
                rank0_print(f"[Unified EEG] saved LoRA: {unified_path}")
                meta_path = os.path.join(training_args.output_dir, "unified_eeg_meta.json")
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(
                        {
                            "unified_eeg_lora": True,
                            "eeg_routes_config": model_args.eeg_routes_config,
                            "eeg_route_meta": getattr(model.config, "eeg_route_meta", None),
                            "lora_r": training_args.lora_r,
                            "lora_alpha": training_args.lora_alpha,
                        },
                        mf,
                        ensure_ascii=False,
                        indent=2,
                    )
                rank0_print(f"[Unified EEG] wrote {meta_path}")
            if getattr(training_args, "eeg_stage2", False):
                torch.save(
                    state_dict,
                    os.path.join(training_args.output_dir, "eeg_com_lora_weights.bin"),
                )
                rank0_print(
                    f"[EEG Stage2] saved LoRA-only copy: "
                    f"{os.path.join(training_args.output_dir, 'eeg_com_lora_weights.bin')}"
                )
                meta_path = os.path.join(training_args.output_dir, "eeg_stage_meta.json")
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(
                        {
                            "eeg_stage2": True,
                            "eeg_stage2_freeze_projectors": bool(
                                getattr(training_args, "eeg_stage2_freeze_projectors", False)
                            ),
                            "eeg_global_mode": getattr(model.config, "eeg_global_mode", None),
                            "eeg_warm_start_hf_dir": getattr(model_args, "eeg_warm_start_hf_dir", None),
                            "lora_r": training_args.lora_r,
                            "lora_alpha": training_args.lora_alpha,
                        },
                        mf,
                        ensure_ascii=False,
                        indent=2,
                    )
                rank0_print(f"[EEG Stage2] wrote {meta_path}")
    else:
        safe_save_model_for_hf_trainer(trainer=trainer,
                                       output_dir=training_args.output_dir)


if __name__ == "__main__":
    if wandb is not None:
        wandb.init(mode="disabled")
    train()
