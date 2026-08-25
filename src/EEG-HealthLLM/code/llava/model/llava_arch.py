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

from __future__ import annotations

import glob
import importlib.util
import inspect
import json
import os
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .multimodal_encoder.builder import build_vision_tower
from .multimodal_projector.builder import build_vision_projector

from llava.constants import (
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    EEG_TOKEN_INDEX,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)

from llava.mm_utils import get_anyres_image_grid_shape

import fs


def _peek_eeg_projector_mid_dim_from_hf(hf_dir: str) -> Optional[int]:
    """ HF  model.eeg_projector.net.0.weight  out_features,  mmap."""
    if not hf_dir or not os.path.isdir(hf_dir):
        return None
    key = "model.eeg_projector.net.0.weight"
    try:
        from safetensors import safe_open
    except ImportError:
        return None
    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            shard = meta.get("weight_map", {}).get(key)
            if not shard:
                return None
            spath = os.path.join(hf_dir, shard)
            if not os.path.isfile(spath):
                return None
            with safe_open(spath, framework="pt", device="cpu") as sf:
                if key not in sf.keys():
                    return None
                return int(sf.get_tensor(key).shape[0])
        except (OSError, json.JSONDecodeError, KeyError):
            return None
    for name in sorted(glob.glob(os.path.join(hf_dir, "model*.safetensors"))):
        if "index" in os.path.basename(name).lower():
            continue
        try:
            with safe_open(name, framework="pt", device="cpu") as sf:
                if key in sf.keys():
                    return int(sf.get_tensor(key).shape[0])
        except OSError:
            continue
    return None


class EegMlpProjector(nn.Module):
    """3xLinear+GELU stack; state_dict keys align with HF checkpoints (`net.{0,2,4}.weight`)."""

    def __init__(self, in_dim: int, mid_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _unwrap_state_dict(obj: Any) -> dict:
    if not isinstance(obj, dict):
        return {}
    for k in ("state_dict", "model_state_dict", "model", "net"):
        v = obj.get(k)
        if isinstance(v, dict):
            return v
    return obj


def _strip_prefix(sd: dict, prefix: str) -> dict:
    if not prefix:
        return dict(sd)
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix) :]] = v
    return out


def _load_hf_eeg_submodules_into_module(
    module: nn.Module,
    hf_dir: str,
    route_name: Optional[str] = None,
) -> int:
    """ Stage1/1.5 HF  eeg_encoder / eeg_projector / global_eeg_projector  module."""
    from safetensors.torch import load_file

    if not hf_dir or not os.path.isdir(hf_dir):
        raise FileNotFoundError(f"HF EEG dir : {hf_dir!r}")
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

    sd = module.state_dict()
    patch: dict = {}
    for k, v in merged.items():
        sub = None
        for pfx in ("model.eeg_encoder.", "model.eeg_projector.", "model.global_eeg_projector."):
            if k.startswith(pfx):
                sub = k[len("model.") :]
                break
        if sub is None and route_name:
            # Released checkpoints store the per-task encoder under the
            # `model.eeg_routes.<task>.*` namespace; map it back onto the
            # route module's flat `eeg_encoder.*` / projector keys.
            rpfx = f"model.eeg_routes.{route_name}."
            if k.startswith(rpfx):
                rest = k[len(rpfx) :]
                for spfx in ("eeg_encoder.", "eeg_projector.", "global_eeg_projector."):
                    if rest.startswith(spfx):
                        sub = rest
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
        module.load_state_dict(patch, strict=False)
    return len(patch)


def _build_eeg_modules_from_manifest(
    manifest_path: str,
    eeg_encoder_checkpoint: Optional[str],
    *,
    hidden_size: int,
    eeg_hf_shape_hint_dir: Optional[str] = None,
) -> Tuple[nn.Module, EegMlpProjector, EegMlpProjector, dict, str]:
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"eeg manifest : {manifest_path}")
    if eeg_encoder_checkpoint and not os.path.isfile(eeg_encoder_checkpoint):
        raise FileNotFoundError(f"EEGEncoder checkpoint : {eeg_encoder_checkpoint}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    branch_root = manifest.get("eeg_branch_root")
    if branch_root:
        branch_root = str(branch_root)
        if not os.path.isabs(branch_root):
            branch_root = os.path.join(os.path.dirname(os.path.abspath(manifest_path)), branch_root)
        branch_root = os.path.abspath(branch_root)
        if not os.path.isfile(os.path.join(branch_root, "model", "EEGEncoder.py")):
            raise FileNotFoundError(
                f"manifest.eeg_branch_root ( model/EEGEncoder.py): {branch_root}"
            )
    else:
        d = os.path.dirname(os.path.abspath(manifest_path))
        branch_root = None
        for _ in range(8):
            if os.path.isfile(os.path.join(d, "model", "EEGEncoder.py")):
                branch_root = d
                break
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
        if branch_root is None:
            raise FileNotFoundError(
                f" manifest  ( model/EEGEncoder.py);"
                f" manifest  eeg_branch_root: {manifest_path}"
            )
    ds_path = os.path.join(branch_root, "model", "EEGEncoder.py")
    if not os.path.isfile(ds_path):
        raise FileNotFoundError(f" EEGEncoder.py( manifest /model): {ds_path}")

    spec = importlib.util.spec_from_file_location("eeg_healthllm_eeg_encoder_dynamic", ds_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f" EEGEncoder : {ds_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    EEGEncoder = mod.EEGEncoder

    dparams = dict(manifest["eeg_encoder_model_params"])
    _allowed = {p for p in inspect.signature(EEGEncoder.__init__).parameters if p != "self"}
    dparams = {k: v for k, v in dparams.items() if k in _allowed}
    dparams["Chans"] = int(manifest["Chans"])
    dparams["Samples"] = int(manifest["Samples"])
    dparams["n_classes"] = len(manifest.get("label_mapping", {})) or 2

    eeg_encoder = EEGEncoder(**dparams)
    miss: List[str] = []
    unexpected: List[str] = []
    if eeg_encoder_checkpoint and os.path.isfile(eeg_encoder_checkpoint):
        miss, unexpected = _load_eeg_encoder_weights(eeg_encoder, eeg_encoder_checkpoint)

    eeg_dim = int(manifest.get("eeg_token_dim", dparams.get("emb_size", 40)))
    global_in = int(manifest.get("eeg_encoder_global_feat_dim", 2 * int(dparams.get("emb_size", 40))))

    mid: Optional[int] = None
    for mk in ("eeg_projector_mid_dim", "eeg_projector_hidden", "eeg_mlp_mid_dim"):
        if mk in manifest and manifest[mk] is not None:
            mid = int(manifest[mk])
            break
    peek = _peek_eeg_projector_mid_dim_from_hf(str(eeg_hf_shape_hint_dir).strip()) if eeg_hf_shape_hint_dir else None
    if mid is None:
        mid = peek
    if mid is None:
        mid = 8192
    if peek is not None and mid != peek:
        print(
            f"[EEG][WARN] projector mid_dim ={mid}  HF hint  net.0 ={peek} ;"
            f" load mismatch,  manifest  eeg_projector_mid_dim={peek}  manifest ."
        )

    eeg_projector = EegMlpProjector(eeg_dim, mid, hidden_size)
    global_eeg_projector = EegMlpProjector(global_in, mid, hidden_size)
    eeg_encoder.eval()

    load_msg = (
        f"missing_keys={miss[:12]}{'...' if len(miss) > 12 else ''} "
        f"unexpected_keys={unexpected[:12]}{'...' if len(unexpected) > 12 else ''}"
    )
    return eeg_encoder, eeg_projector, global_eeg_projector, manifest, load_msg


class EEGRouteModule(nn.Module):
    """:EEGEncoder + seq/global projector(unified )."""

    def __init__(self):
        super().__init__()
        self.eeg_encoder: Optional[nn.Module] = None
        self.eeg_projector: Optional[EegMlpProjector] = None
        self.global_eeg_projector: Optional[EegMlpProjector] = None
        self.eeg_global_mode = "global_plus_seq"

    def build_from_manifest(
        self,
        manifest_path: str,
        eeg_encoder_checkpoint: str,
        *,
        hidden_size: int,
        eeg_global_mode: str = "global_plus_seq",
        eeg_hf_shape_hint_dir: Optional[str] = None,
    ) -> str:
        eeg_encoder, eeg_proj, global_proj, manifest, load_msg = _build_eeg_modules_from_manifest(
            manifest_path,
            eeg_encoder_checkpoint,
            hidden_size=hidden_size,
            eeg_hf_shape_hint_dir=eeg_hf_shape_hint_dir,
        )
        self.eeg_encoder = eeg_encoder
        self.eeg_projector = eeg_proj
        self.global_eeg_projector = global_proj
        self.eeg_global_mode = eeg_global_mode
        mid = int(manifest.get("eeg_projector_mid_dim") or getattr(eeg_proj.net[0], "out_features", 0))
        print(
            f"[EEG][route] projector MLP: mid_dim={mid}  "
            f"(seq_in={int(manifest.get('eeg_token_dim', 40))}, hidden={hidden_size}); "
            f"hint_dir={eeg_hf_shape_hint_dir!r}"
        )
        return load_msg

    def load_hf_weights(self, hf_dir: str, route_name: Optional[str] = None) -> int:
        return _load_hf_eeg_submodules_into_module(self, hf_dir, route_name=route_name)

    def encode(self, eegs: torch.Tensor, tgt_dtype: torch.dtype) -> torch.Tensor:
        if self.eeg_encoder is None or self.eeg_projector is None or self.global_eeg_projector is None:
            raise RuntimeError("EEGRouteModule not built")
        self.eeg_encoder.eval()
        p0 = next(self.eeg_encoder.parameters())
        eeg_in = eegs.to(device=p0.device, dtype=p0.dtype)
        with torch.no_grad():
            tokens, feat = self.eeg_encoder.forward_features(eeg_in)
        tokens = tokens.to(dtype=tgt_dtype)
        feat = feat.to(dtype=tgt_dtype)
        seq = self.eeg_projector(tokens)
        mode = self.eeg_global_mode
        if mode == "seq_only":
            out = seq
        elif mode == "global_only":
            out = self.global_eeg_projector(feat).unsqueeze(1)
        elif mode == "global_plus_seq":
            g = self.global_eeg_projector(feat).unsqueeze(1)
            out = torch.cat([g, seq], dim=1)
        else:
            raise ValueError(f"Unknown eeg_global_mode={mode!r}")
        return out.to(dtype=tgt_dtype)


def _load_eeg_encoder_weights(module: nn.Module, ckpt_path: str) -> Tuple[List[str], List[str]]:
    raw = torch.load(ckpt_path, map_location="cpu")
    sd = _unwrap_state_dict(raw)
    if not sd:
        inc = module.load_state_dict({}, strict=False)
        return list(inc.missing_keys), list(inc.unexpected_keys)
    keys_in_module = set(module.state_dict().keys())
    best_sub: Optional[dict] = None
    best_score = -1
    for pref in ("module.", "model.", ""):
        sub = _strip_prefix(sd, pref) if pref else dict(sd)
        score = sum(1 for k in sub if k in keys_in_module)
        if score > best_score:
            best_score = score
            best_sub = sub
    if best_sub is None:
        best_sub = dict(sd)
    inc = module.load_state_dict(best_sub, strict=False)
    return list(inc.missing_keys), list(inc.unexpected_keys)


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        self.eeg_encoder: Optional[nn.Module] = None
        self.eeg_projector: Optional[EegMlpProjector] = None
        self.global_eeg_projector: Optional[EegMlpProjector] = None
        self.eeg_routes: Optional[nn.ModuleDict] = None
        self._active_eeg_route: Optional[str] = None

        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            self.mm_projector = build_vision_projector(config)

            if "unpad" in getattr(config, "mm_patch_merge_type", ""):
                self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=self.dtype))

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None):
        vision_tower = model_args.vision_tower
        mm_vision_select_layer = model_args.mm_vision_select_layer
        mm_vision_select_feature = model_args.mm_vision_select_feature
        pretrain_mm_mlp_adapter = model_args.pretrain_mm_mlp_adapter
        mm_patch_merge_type = model_args.mm_patch_merge_type

        self.config.mm_vision_tower = vision_tower

        if self.get_vision_tower() is None:
            vision_tower = build_vision_tower(model_args)

            if fsdp is not None and len(fsdp) > 0:
                self.vision_tower = [vision_tower]
            else:
                self.vision_tower = vision_tower
        else:
            if fsdp is not None and len(fsdp) > 0:
                vision_tower = self.vision_tower[0]
            else:
                vision_tower = self.vision_tower
            vision_tower.load_model()

        self.config.use_mm_proj = True
        self.config.mm_projector_type = getattr(model_args, "mm_projector_type", "linear")
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature
        self.config.mm_patch_merge_type = mm_patch_merge_type

        if getattr(self, "mm_projector", None) is None:
            self.mm_projector = build_vision_projector(self.config)

            if "unpad" in mm_patch_merge_type:
                embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
                self.image_newline = nn.Parameter(torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std)
        else:
            for p in self.mm_projector.parameters():
                p.requires_grad = True

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = fs.load(pretrain_mm_mlp_adapter, map_location="cpu")

            def get_w(weights, keyword):
                return {k.split(keyword + ".")[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, "mm_projector"))

    def initialize_eeg_modules(
        self,
        manifest_path: str,
        eeg_encoder_checkpoint: str,
        *,
        eeg_hf_shape_hint_dir: Optional[str] = None,
    ) -> str:
        hidden = int(self.config.hidden_size)
        eeg_encoder, eeg_projector, global_eeg_projector, manifest, load_msg = _build_eeg_modules_from_manifest(
            manifest_path,
            eeg_encoder_checkpoint,
            hidden_size=hidden,
            eeg_hf_shape_hint_dir=eeg_hf_shape_hint_dir,
        )
        self.eeg_encoder = eeg_encoder
        self.eeg_projector = eeg_projector
        self.global_eeg_projector = global_eeg_projector

        eeg_dim = int(manifest.get("eeg_token_dim", 40))
        global_in = int(manifest.get("eeg_encoder_global_feat_dim", 2 * eeg_dim))
        mid = int(manifest.get("eeg_projector_mid_dim") or eeg_projector.net[0].out_features)

        self.config.eeg_token_dim = eeg_dim
        self.config.eeg_seq_len = int(manifest.get("tokens_sequence_length_2N", 0))
        self.config.eeg_projector_mid_dim = mid

        print(
            f"[EEG] projector MLP: mid_dim={mid}  (seq_in={eeg_dim}, global_in={global_in}, hidden={hidden}); "
            f"hint_dir={eeg_hf_shape_hint_dir!r}"
        )

        self.eeg_encoder.eval()
        return load_msg

    def initialize_eeg_routes(self, routes_config_path: str) -> None:
        if not os.path.isfile(routes_config_path):
            raise FileNotFoundError(f"eeg routes config : {routes_config_path}")
        with open(routes_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config_dir = os.path.dirname(os.path.abspath(routes_config_path))

        def resolve_route_path(path: Optional[str]) -> Optional[str]:
            if not path or os.path.isabs(path):
                return path
            return os.path.normpath(os.path.join(config_dir, path))

        routes_cfg = cfg.get("routes") or {}
        if not routes_cfg:
            raise ValueError(f"routes config  routes: {routes_config_path}")

        modules = nn.ModuleDict()
        route_meta = {}
        hidden = int(self.config.hidden_size)
        for name, rc in routes_cfg.items():
            route_mod = EEGRouteModule()
            manifest_path = resolve_route_path(rc["manifest"])
            checkpoint_path = resolve_route_path(rc.get("eeg_encoder_checkpoint"))
            hint = resolve_route_path(rc.get("hf_projector_dir"))
            load_msg = route_mod.build_from_manifest(
                manifest_path,
                checkpoint_path,
                hidden_size=hidden,
                eeg_global_mode=rc.get("eeg_global_mode", "global_plus_seq"),
                eeg_hf_shape_hint_dir=hint if hint and os.path.isdir(hint) else None,
            )
            n_hf = route_mod.load_hf_weights(hint, route_name=name) if hint else 0
            route_mod.eval()
            route_mod.requires_grad_(False)
            modules[name] = route_mod
            route_meta[name] = {
                "eeg_insert_len": int(rc["eeg_insert_len"]),
                "eeg_global_mode": rc.get("eeg_global_mode", "global_plus_seq"),
            }
            print(
                f"[EEG][route={name}] init ok insert_len={route_meta[name]['eeg_insert_len']} "
                f"hf_tensors={n_hf} eeg_encoder_load={load_msg}"
            )
        self.eeg_routes = modules
        self.config.eeg_route_meta = route_meta
        self.config.unified_eeg_routes = True


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of PIL image (width, height).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    if original_aspect_ratio > current_aspect_ratio:
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def encode_images(self, images):
        image_features = self.get_model().get_vision_tower()(images)
        image_features = self.get_model().mm_projector(image_features)
        return image_features

    @staticmethod
    def _truncate_multimodal_pair_to_max_len(cur_embeds, cur_labels, max_len, ignore_index):
        """
        Truncate (embeds, labels) to max_len. Prefer keeping the tail so assistant answer
        tokens (usually after image + question) are not removed by a naive [:max_len] cut.
        """
        seq_len = int(cur_embeds.shape[0])
        if seq_len <= max_len:
            return cur_embeds, cur_labels

        tail_e = cur_embeds[-max_len:]
        tail_l = cur_labels[-max_len:]
        if tail_l.ne(ignore_index).any():
            return tail_e, tail_l

        head_e = cur_embeds[:max_len]
        head_l = cur_labels[:max_len]
        if head_l.ne(ignore_index).any():
            return head_e, head_l

        return tail_e, tail_l

    def _encode_eeg_batch(self, eegs: torch.Tensor, route: Optional[str] = None) -> torch.Tensor:
        m = self.get_model()
        route = route or getattr(m, "_active_eeg_route", None)
        if getattr(m, "eeg_routes", None) is not None and len(m.eeg_routes) > 0:
            if not route:
                raise RuntimeError(
                    "Unified multi-route EEG: set model._active_eeg_route before forward (one route per batch)."
                )
            if route not in m.eeg_routes:
                raise ValueError(f"Unknown eeg route {route!r}; available={list(m.eeg_routes.keys())}")
            tgt_dtype = m.embed_tokens.weight.dtype
            return m.eeg_routes[route].encode(eegs, tgt_dtype)

        if m.eeg_encoder is None or m.eeg_projector is None or m.global_eeg_projector is None:
            raise RuntimeError("EEG modules not initialized; call initialize_eeg_modules first.")
        tgt_dtype = m.embed_tokens.weight.dtype
        m.eeg_encoder.eval()
        p0 = next(m.eeg_encoder.parameters())
        eeg_in = eegs.to(device=p0.device, dtype=p0.dtype)
        with torch.no_grad():
            tokens, feat = m.eeg_encoder.forward_features(eeg_in)
        mode = getattr(self.config, "eeg_global_mode", "seq_only")
        tokens = tokens.to(dtype=tgt_dtype)
        feat = feat.to(dtype=tgt_dtype)
        seq = m.eeg_projector(tokens)
        if mode == "seq_only":
            out = seq
        elif mode == "global_only":
            out = m.global_eeg_projector(feat).unsqueeze(1)
        elif mode == "global_plus_seq":
            g = m.global_eeg_projector(feat).unsqueeze(1)
            out = torch.cat([g, seq], dim=1)
        else:
            raise ValueError(f"Unknown eeg_global_mode={mode!r}")
        return out.to(dtype=tgt_dtype)

    def _merge_sample_with_image_and_eeg(
        self,
        cur_input_ids: torch.Tensor,
        cur_labels: torch.Tensor,
        image_queue: Sequence[torch.Tensor],
        im_ptr: List[int],
        eeg_block: Optional[torch.Tensor],
        embed_tokens,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = cur_input_ids.device
        im_pos = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist()
        ee_pos = torch.where(cur_input_ids == EEG_TOKEN_INDEX)[0].tolist()
        specials: List[Tuple[int, str]] = [(int(p), "im") for p in im_pos] + [(int(p), "ee") for p in ee_pos]
        specials.sort(key=lambda x: x[0])

        parts_e: List[torch.Tensor] = []
        parts_l: List[torch.Tensor] = []
        prev = 0
        for pos, kind in specials:
            if pos > prev:
                tid = cur_input_ids[prev:pos]
                parts_e.append(embed_tokens(tid))
                parts_l.append(cur_labels[prev:pos])
            if kind == "im":
                if im_ptr[0] >= len(image_queue):
                    raise RuntimeError("IMAGE_TOKEN_INDEX  image feature .")
                blk = image_queue[im_ptr[0]]
                im_ptr[0] += 1
                parts_e.append(blk)
                parts_l.append(
                    torch.full((blk.shape[0],), IGNORE_INDEX, device=device, dtype=cur_labels.dtype)
                )
            else:
                if eeg_block is None:
                    raise RuntimeError(" EEG_TOKEN_INDEX  eeg .")
                parts_e.append(eeg_block)
                parts_l.append(
                    torch.full((eeg_block.shape[0],), IGNORE_INDEX, device=device, dtype=cur_labels.dtype)
                )
            prev = pos + 1
        if prev < cur_input_ids.shape[0]:
            tid = cur_input_ids[prev:]
            parts_e.append(embed_tokens(tid))
            parts_l.append(cur_labels[prev:])

        cur_e = torch.cat(parts_e, dim=0).to(device=self.device)
        cur_l = torch.cat(parts_l, dim=0)
        return cur_e, cur_l

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        images,
        image_sizes=None,
        eegs: Optional[torch.Tensor] = None,
    ):
        vision_tower = self.get_vision_tower()
        meta = self.get_model()
        has_eeg = eegs is not None and (
            getattr(meta, "eeg_encoder", None) is not None
            or (getattr(meta, "eeg_routes", None) is not None and len(meta.eeg_routes) > 0)
        )
        has_img = vision_tower is not None and images is not None

        if input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if not has_img and not has_eeg:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        image_features_list: List[torch.Tensor] = []
        if has_img:
            if type(images) is list or images.ndim == 5:
                if type(images) is list:
                    images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
                concat_images = torch.cat([image for image in images], dim=0)
                image_features = self.encode_images(concat_images)
                split_sizes = [image.shape[0] for image in images]
                image_features = torch.split(image_features, split_sizes, dim=0)
                mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
                image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
                if mm_patch_merge_type == "flat":
                    image_features = [x.flatten(0, 1) for x in image_features]
                elif mm_patch_merge_type.startswith("spatial"):
                    new_image_features = []
                    for image_idx, image_feature in enumerate(image_features):
                        if image_feature.shape[0] > 1:
                            base_image_feature = image_feature[0]
                            image_feature = image_feature[1:]
                            height = width = self.get_vision_tower().num_patches_per_side
                            assert height * width == base_image_feature.shape[0]
                            if image_aspect_ratio == "anyres":
                                num_patch_width, num_patch_height = get_anyres_image_grid_shape(
                                    image_sizes[image_idx],
                                    self.config.image_grid_pinpoints,
                                    self.get_vision_tower().config.image_size,
                                )
                                image_feature = image_feature.view(
                                    num_patch_height, num_patch_width, height, width, -1
                                )
                            else:
                                raise NotImplementedError
                            if "unpad" in mm_patch_merge_type:
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = unpad_image(image_feature, image_sizes[image_idx])
                                image_feature = torch.cat(
                                    (
                                        image_feature,
                                        self.model.image_newline[:, None, None]
                                        .expand(*image_feature.shape[:-1], 1)
                                        .to(image_feature.device),
                                    ),
                                    dim=-1,
                                )
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            else:
                                image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                                image_feature = image_feature.flatten(0, 3)
                            image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                        else:
                            image_feature = image_feature[0]
                            if "unpad" in mm_patch_merge_type:
                                image_feature = torch.cat(
                                    (
                                        image_feature,
                                        self.model.image_newline[None].to(image_feature.device),
                                    ),
                                    dim=0,
                                )
                        new_image_features.append(image_feature)
                    image_features = new_image_features
                else:
                    raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
            else:
                image_features = self.encode_images(images)

            if isinstance(image_features, torch.Tensor):
                image_features_list = list(torch.unbind(image_features, dim=0))
            else:
                image_features_list = list(image_features)

        eeg_embeds: Optional[torch.Tensor] = None
        if has_eeg:
            eeg_embeds = self._encode_eeg_batch(eegs.to(device=input_ids.device))

        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError

        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        input_ids = [
            cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)
        ]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        embed_tokens = self.get_model().embed_tokens

        for batch_idx, cur_input_ids in enumerate(input_ids):
            cur_labels = labels[batch_idx]
            eeg_block = eeg_embeds[batch_idx] if eeg_embeds is not None else None
            num_images = int((cur_input_ids == IMAGE_TOKEN_INDEX).sum().item())

            if not has_img and num_images > 0:
                raise ValueError(" IMAGE_TOKEN_INDEX  images.")

            if has_img and num_images == 0:
                cur_image_features = image_features_list[cur_image_idx]
                cur_image_idx += 1
                if not has_eeg or (cur_input_ids == EEG_TOKEN_INDEX).sum() == 0:
                    cur_input_embeds_1 = embed_tokens(cur_input_ids)
                    cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                    new_input_embeds.append(cur_input_embeds)
                    new_labels.append(cur_labels)
                    continue

            if has_img and num_images > 0 and not has_eeg:
                image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [
                    cur_input_ids.shape[0]
                ]
                cur_input_ids_noim = []
                cur_labels_noim = []
                for i in range(len(image_token_indices) - 1):
                    cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                    cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                split_sizes = [x.shape[0] for x in cur_labels_noim]
                cur_input_embeds = embed_tokens(torch.cat(cur_input_ids_noim))
                cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
                cur_new_input_embeds = []
                cur_new_labels = []

                for i in range(num_images + 1):
                    cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                    cur_new_labels.append(cur_labels_noim[i])
                    if i < num_images:
                        cur_image_features = image_features_list[cur_image_idx]
                        cur_image_idx += 1
                        cur_new_input_embeds.append(cur_image_features)
                        cur_new_labels.append(
                            torch.full(
                                (cur_image_features.shape[0],),
                                IGNORE_INDEX,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )

                cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

                cur_new_input_embeds = torch.cat(cur_new_input_embeds)
                cur_new_labels = torch.cat(cur_new_labels)

                new_input_embeds.append(cur_new_input_embeds)
                new_labels.append(cur_new_labels)
                continue

            ptr = [cur_image_idx]
            cur_e, cur_l = self._merge_sample_with_image_and_eeg(
                cur_input_ids,
                cur_labels,
                image_features_list,
                ptr,
                eeg_block,
                embed_tokens,
            )
            cur_image_idx = ptr[0]
            new_input_embeds.append(cur_e)
            new_labels.append(cur_l)

        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if tokenizer_model_max_length is not None:
            new_input_embeds, new_labels = zip(
                *[
                    self._truncate_multimodal_pair_to_max_len(e, l, tokenizer_model_max_length, IGNORE_INDEX)
                    for e, l in zip(new_input_embeds, new_labels)
                ]
            )
            new_input_embeds, new_labels = list(new_input_embeds), list(new_labels)

        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full(
            (batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        # generate()  attention_mask=None; mask,  None.
        if _attention_mask is not None:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location="cpu")
                embed_tokens_weight = mm_projector_weights["model.embed_tokens.weight"]
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(
                        f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. "
                        f"Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}."
                    )
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
