#!/usr/bin/env python3
"""Closed-set EEG-HealthLLM evaluation for binary and three-class tasks."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime
from typing import Any, Optional

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODE_DIR = os.path.dirname(_THIS_DIR)
_UNIFIED_ROOT = os.path.dirname(_CODE_DIR)


def _resolve_eeg_branch_root() -> str:
    env_root = os.environ.get("EEG_ROOT")
    if env_root and os.path.isfile(os.path.join(env_root, "eeg_io_utils.py")):
        return env_root
    shared_root = os.path.join(_UNIFIED_ROOT, "shared")
    if os.path.isfile(os.path.join(shared_root, "eeg_io_utils.py")):
        return shared_root
    cur = _UNIFIED_ROOT
    while cur:
        if os.path.isfile(os.path.join(cur, "eeg_io_utils.py")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.dirname(_UNIFIED_ROOT)


_EEG_BRANCH = _resolve_eeg_branch_root()
_TRAIN_SCRIPT_DIR = os.path.join(_CODE_DIR, "train")
if _TRAIN_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_SCRIPT_DIR)
from patch_llava_arch import bootstrap_unified_llava

bootstrap_unified_llava(extra_paths=(_EEG_BRANCH, _UNIFIED_ROOT))

_BRANCH_ROOT = _EEG_BRANCH

_DEFAULT_EEG_MANIFEST = None
_DEFAULT_EEG_ENCODER_CKPT = None
_DEFAULT_EVAL_OUTPUT_DIR = os.path.join(_UNIFIED_ROOT, "eval_out")

import torch
import transformers

import llava.conversation as conversation_lib
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_eeg_token
from llava.model.language_model.llava_phi3 import LlavaPhiForCausalLM

from eeg_io_utils import load_eeg_array, load_eeg_npy, npy_to_eeg_encoder_batch, resolve_eeg_path


def _load_hf_checkpoint_tensors(ckpt_dir: str) -> dict:
    from safetensors.torch import load_file

    merged: dict = {}
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "model*.safetensors"))):
        if "index" in os.path.basename(path).lower():
            continue
        merged.update(load_file(path))
    if not merged:
        bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
        if os.path.isfile(bin_path):
            merged = torch.load(bin_path, map_location="cpu")
    return merged


def _patch_eeg_submodules_from_hf_checkpoint(
    model: torch.nn.Module,
    ckpt_dir: str,
    *,
    load_eeg_projector: bool = True,
) -> int:
    ckpt_sd = _load_hf_checkpoint_tensors(ckpt_dir)
    if not ckpt_sd:
        return 0
    model_sd = model.state_dict()
    patch = {}
    for k, v in ckpt_sd.items():
        if k.startswith("model.eeg_projector") and not load_eeg_projector:
            continue
        if not (k.startswith("model.eeg_encoder") or k.startswith("model.eeg_projector") or k.startswith("model.global_eeg_projector")):
            continue
        if k not in model_sd:
            continue
        if model_sd[k].shape != v.shape:
            raise RuntimeError(f": {k}  ckpt={tuple(v.shape)}  model={tuple(model_sd[k].shape)}")
        dst = model_sd[k]
        patch[k] = v.to(device=dst.device, dtype=dst.dtype)
    if patch:
        model.load_state_dict(patch, strict=False)
    return len(patch)


def setup_eeg_for_eval(
    model: torch.nn.Module,
    ckpt_dir: str,
    manifest_path: str,
    eeg_encoder_checkpoint: str,
    torch_dtype: torch.dtype,
    *,
    load_eeg_projector: bool = True,
) -> None:
    meta = model.get_model()
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"eeg manifest : {manifest_path}")
    if not os.path.isfile(eeg_encoder_checkpoint):
        raise FileNotFoundError(f"EEGEncoder weightsEnglish: {eeg_encoder_checkpoint}")

    if meta.eeg_encoder is None or meta.eeg_projector is None:
        incomp = meta.initialize_eeg_modules(manifest_path, eeg_encoder_checkpoint)
        print(f"[EEG] initialize_eeg_modules(load_eeg_encoder): {incomp}")

    n = _patch_eeg_submodules_from_hf_checkpoint(model, ckpt_dir, load_eeg_projector=load_eeg_projector)
    if load_eeg_projector:
        print(f"[EEG]  HF checkpoint  eeg_encoder/eeg_projector : {n}")
    else:
        print(f"[EEG]  HF checkpoint  eeg_encoder ( eeg_projector, ): {n}")

    emb_dev = meta.embed_tokens.weight.device
    meta.eeg_encoder.to(device=emb_dev, dtype=torch_dtype)
    meta.eeg_projector.to(device=emb_dev, dtype=torch_dtype)
    meta.global_eeg_projector.to(device=emb_dev, dtype=torch_dtype)


def setup_unified_eeg_routes_for_eval(
    model: torch.nn.Module,
    routes_config: str,
    torch_dtype: torch.dtype,
) -> None:
    meta = model.get_model()
    meta.initialize_eeg_routes(routes_config)
    emb_dev = meta.embed_tokens.weight.device
    for route_name, route_mod in meta.eeg_routes.items():
        route_mod.to(device=emb_dev, dtype=torch_dtype)
        print(f"[EEG][unified] route={route_name} ready on {emb_dev}")


def _is_peft_adapter_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def _is_hf_trainer_checkpoint(path: str) -> bool:
    """HF Trainer  checkpoint( model.safetensors,  adapter_config.json)."""
    if _is_peft_adapter_dir(path):
        return False
    if not os.path.isfile(os.path.join(path, "trainer_state.json")):
        return False
    return os.path.isfile(os.path.join(path, "model.safetensors")) or os.path.isfile(
        os.path.join(path, "pytorch_model.bin")
    )


def _load_lora_tensors_from_trainer_ckpt(ckpt_dir: str) -> dict:
    st_path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.isfile(st_path):
        from safetensors import safe_open

        sd = {}
        with safe_open(st_path, framework="pt") as f:
            for k in f.keys():
                if "lora_" in k.lower():
                    sd[k] = f.get_tensor(k)
        return sd
    bin_path = os.path.join(ckpt_dir, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        sd = torch.load(bin_path, map_location="cpu")
        return {k: v for k, v in sd.items() if "lora_" in k.lower()}
    return {}


def _materialize_peft_adapter_from_trainer_ckpt(ckpt_dir: str, parent_peft_dir: str) -> str:
    """ HF Trainer checkpoint  LoRA  PEFT ,  PeftModel ."""
    import shutil
    import tempfile

    lora_sd = _load_lora_tensors_from_trainer_ckpt(ckpt_dir)
    if not lora_sd:
        raise ValueError(f"Trainer checkpoint  LoRA : {ckpt_dir}")
    tmp = tempfile.mkdtemp(prefix=f"unified_peft_{os.path.basename(ckpt_dir)}_")
    shutil.copy2(os.path.join(parent_peft_dir, "adapter_config.json"), tmp)
    torch.save(lora_sd, os.path.join(tmp, "adapter_model.bin"))
    return tmp


def _load_unified_model_for_eval(args: argparse.Namespace, torch_dtype: torch.dtype, device: torch.device):
    phi_b = (args.phi_base_model_path or "").strip()
    if not phi_b:
        raise ValueError("unified eval  --phi_base_model_path")
    if not args.eeg_routes_config:
        raise ValueError("unified eval  --eeg_routes_config")
    mp = args.model_path
    print(f"[load][unified] Phi base: {phi_b}")
    print(f"[load][unified] weights: {mp}")
    model = LlavaPhiForCausalLM.from_pretrained(
        phi_b,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    setup_unified_eeg_routes_for_eval(model, args.eeg_routes_config, torch_dtype)
    try:
        from peft import PeftModel
    except ImportError as e:
        raise RuntimeError(" peft  unified PEFT ") from e

    if _is_hf_trainer_checkpoint(mp):
        parent = os.path.dirname(os.path.abspath(mp))
        if not _is_peft_adapter_dir(parent):
            raise ValueError(
                f"Trainer checkpoint  PEFT ,  adapter_config.json: {parent}"
            )
        peft_dir = _materialize_peft_adapter_from_trainer_ckpt(mp, parent)
        print(f"[load][unified] HF trainer ckpt -> temp PEFT adapter: {peft_dir}")
        print(f"[load][unified] LoRA source: {mp}")
        model = PeftModel.from_pretrained(model, peft_dir, torch_dtype=torch_dtype)
    else:
        print(f"[load][unified] PEFT dir: {mp}")
        model = PeftModel.from_pretrained(model, mp, torch_dtype=torch_dtype)

    # LoRA  PeftModel.from_pretrained(adapter_model.bin) ; load unified_eeg_lora_weights.bin
    # ( load  key  missing=671 unexpected=384, )
    lora_path = (args.unified_lora_weights or "").strip()
    if lora_path and os.path.isfile(lora_path):
        print(
            f"[load][unified] skip redundant --unified_lora_weights {lora_path} "
            "(already loaded via PeftModel.from_pretrained)"
        )
    tok_src = mp if os.path.isfile(os.path.join(mp, "tokenizer.model")) else phi_b
    if not os.path.isfile(os.path.join(tok_src, "tokenizer.model")):
        parent = os.path.dirname(os.path.abspath(mp))
        if os.path.isfile(os.path.join(parent, "tokenizer.model")):
            tok_src = parent
    tokenizer = transformers.AutoTokenizer.from_pretrained(tok_src, use_fast=False, trust_remote_code=True)
    return model, tokenizer


def _strip_state_dict_prefix(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k
        for p in ("base_model.model.", "base_model.", "model."):
            if nk.startswith(p):
                nk = nk[len(p) :]
                break
        out[nk] = v
    return out


def _load_model_for_eval(args: argparse.Namespace, torch_dtype: torch.dtype, device: torch.device):
    """HF ,  Phi base + PEFT adapter + non_lora + EEG merge."""
    if args.unified_eeg_lora:
        return _load_unified_model_for_eval(args, torch_dtype, device)

    mp = args.model_path
    phi_b = (args.phi_base_model_path or "").strip()
    eeg_merge = (args.eeg_hf_merge_dir or "").strip()

    if phi_b and _is_peft_adapter_dir(mp):
        print(f"[load] PEFT adapter : {mp}")
        print(f"[load] Phi base: {phi_b}")
        model = LlavaPhiForCausalLM.from_pretrained(
            phi_b,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        merge_dir = eeg_merge or mp
        setup_eeg_for_eval(
            model,
            merge_dir,
            args.eeg_manifest_path,
            args.eeg_encoder_checkpoint,
            torch_dtype,
            load_eeg_projector=not args.untrained_eeg_projector,
        )
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, mp, torch_dtype=torch_dtype)
        except ImportError as e:
            raise RuntimeError(" peft  PEFT adapter ") from e
        nlp = os.path.join(mp, "non_lora_trainables.bin")
        if os.path.isfile(nlp):
            w = torch.load(nlp, map_location="cpu")
            if isinstance(w, dict):
                w = _strip_state_dict_prefix(w)
            inc = model.load_state_dict(w, strict=False)
            print(f"[load] non_lora_trainables.bin: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
        if eeg_merge and os.path.abspath(eeg_merge) != os.path.abspath(merge_dir):
            n2 = _patch_eeg_submodules_from_hf_checkpoint(
                model, eeg_merge, load_eeg_projector=not args.untrained_eeg_projector
            )
            print(f"[load]  eeg_hf_merge_dir  EEG : {n2}")
        tok_src = mp if os.path.isfile(os.path.join(mp, "tokenizer.model")) else phi_b
        tokenizer = transformers.AutoTokenizer.from_pretrained(tok_src, use_fast=False, trust_remote_code=True)
        return model, tokenizer

    print(f"[load] HF  merged : {mp}")
    model = LlavaPhiForCausalLM.from_pretrained(
        mp,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    merge_dir = eeg_merge or mp
    setup_eeg_for_eval(
        model,
        merge_dir,
        args.eeg_manifest_path,
        args.eeg_encoder_checkpoint,
        torch_dtype,
        load_eeg_projector=not args.untrained_eeg_projector,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(mp, use_fast=False, trust_remote_code=True)
    return model, tokenizer


def _manifest_path_for_eval(args: argparse.Namespace) -> str:
    if args.unified_eeg_lora and args.eeg_routes_config and args.eeg_route:
        with open(args.eeg_routes_config, "r", encoding="utf-8") as f:
            routes = json.load(f).get("routes") or {}
        if args.eeg_route not in routes:
            raise ValueError(f"eeg_route={args.eeg_route!r} not in routes config")
        manifest_path = routes[args.eeg_route]["manifest"]
        if not os.path.isabs(manifest_path):
            config_dir = os.path.dirname(os.path.abspath(args.eeg_routes_config))
            manifest_path = os.path.normpath(os.path.join(config_dir, manifest_path))
        return manifest_path
    return args.eeg_manifest_path


def _load_manifest_label_mapping(manifest_path: str) -> dict[int, str]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    raw = manifest.get("label_mapping") or {"0": "no", "1": "yes"}
    return {int(k): str(v) for k, v in raw.items()}


def _class_names_from_mapping(label_mapping: dict[int, str]) -> list[str]:
    return [label_mapping[k] for k in sorted(label_mapping.keys())]


def _is_multiclass(label_mapping: dict[int, str]) -> bool:
    return len(label_mapping) > 2


def _gold_label_emotion(row: dict, label_mapping: dict[int, str]) -> int:
    if "label" in row:
        return int(row["label"])
    inv = {v.lower(): int(k) for k, v in label_mapping.items()}
    for c in reversed(row.get("conversations", [])):
        if c.get("from") == "gpt":
            t = c.get("value", "").strip().lower()
            if t in inv:
                return inv[t]
            for name, idx in inv.items():
                if t.startswith(name):
                    return idx
    raise ValueError(f": {row.get('id')}")


def _parse_pred_emotion(text: str, class_names: list[str]) -> Optional[int]:
    t = (text or "").lower().strip()
    if not t:
        return None
    for idx, name in enumerate(class_names):
        pat = rf"\b{re.escape(name.lower())}\b"
        if re.search(pat, t):
            return idx
    first = re.split(r"[\s,.;:!?]+", t)[0]
    for idx, name in enumerate(class_names):
        if first == name.lower():
            return idx
    return None


def _multiclass_confusion(y_true: list[int], y_pred: list[int], n_classes: int) -> list[list[int]]:
    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt)][int(yp)] += 1
    return cm


def _extended_metrics_multiclass(
    y_true: list[int],
    y_pred: list[int],
    abstain: int,
    n_classes: int,
) -> dict[str, Any]:
    n = len(y_true)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n else 0.0
    cm = _multiclass_confusion(y_true, y_pred, n_classes)
    try:
        from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

        bacc = float(balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        kappa = float(cohen_kappa_score(y_true, y_pred))
    except ImportError:
        per_class_recall = []
        for c in range(n_classes):
            denom = sum(1 for t in y_true if t == c)
            hit = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
            per_class_recall.append(hit / denom if denom else 0.0)
        bacc = float(sum(per_class_recall) / n_classes) if n_classes else 0.0
        macro_f1 = 0.0
        kappa = 0.0
    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "cohen_kappa": kappa,
        "confusion_matrix": cm,
        "abstain_unparsed": abstain,
    }


def _gold_label(row: dict) -> int:
    if "label" in row:
        return int(row["label"])
    for c in reversed(row.get("conversations", [])):
        if c.get("from") == "gpt":
            t = c.get("value", "").strip().lower()
            if t.startswith("yes"):
                return 1
            if t.startswith("no"):
                return 0
    raise ValueError(f": {row.get('id')}")


def _parse_pred_yes_no(text: str) -> Optional[int]:
    t = (text or "").lower()
    m = re.search(r"\b(yes|no)\b", t)
    if not m:
        return None
    return 1 if m.group(1) == "yes" else "no" and 0  # bug fix below


def _parse_pred_yes_no_fixed(text: str) -> Optional[int]:
    t = (text or "").lower()
    m = re.search(r"\b(yes|no)\b", t)
    if not m:
        return None
    return 1 if m.group(1) == "yes" else 0


def _get_last_llava_prefill_seq_len(model: torch.nn.Module) -> Optional[int]:
    candidates: list[Any] = [model]
    gb = getattr(model, "get_base_model", None)
    if callable(gb):
        try:
            candidates.append(gb())
        except (TypeError, AttributeError):
            pass
    for attr in ("model", "base_model"):
        c = getattr(model, attr, None)
        if c is not None:
            candidates.append(c)
            mm = getattr(c, "model", None)
            if mm is not None:
                candidates.append(mm)
    for c in candidates:
        if c is None:
            continue
        v = getattr(c, "_last_llava_prefill_seq_len", None)
        if v is not None:
            return int(v)
    return None


def _extract_assistant_reply(full_text: str) -> str:
    role = conv_templates["phi3_instruct"].roles[1]
    if role in full_text:
        return full_text.split(role, 1)[-1].strip()
    for marker in ("<|assistant|>", "ASSISTANT:", "Assistant:"):
        if marker in full_text:
            return full_text.split(marker, 1)[-1].strip()
    return full_text.strip()


def _decode_eeg_generate_output(
    tokenizer,
    out: torch.Tensor,
    input_ids: torch.Tensor,
    model: torch.nn.Module,
) -> tuple[str, str]:
    seq = out[0] if out.dim() > 1 else out.reshape(-1)
    plen = _get_last_llava_prefill_seq_len(model)
    tok_plen = int(input_ids.shape[1])
    if plen is not None and seq.shape[0] > plen:
        gen_ids = seq[plen:]
    elif seq.shape[0] > tok_plen:
        gen_ids = seq[tok_plen:]
    else:
        gen_ids = seq

    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    reply_raw = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
    if reply or reply_raw:
        return reply, reply_raw

    full_raw = tokenizer.decode(seq, skip_special_tokens=False)
    full_clean = _extract_assistant_reply(tokenizer.decode(seq, skip_special_tokens=True))
    return full_clean.strip(), full_raw.strip()


def _yes_no_str(y: int) -> str:
    return "yes" if int(y) == 1 else "no"


def _binary_confusion(y_true: list[int], y_pred: list[int]) -> list[list[int]]:
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            tp += 1
    return [[tn, fp], [fn, tp]]


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _extended_metrics(y_true: list[int], y_pred: list[int], abstain: int) -> dict[str, Any]:
    """Acc / Sens / Spec / BAcc / Macro-F1 / Kappa / CM()."""
    sens = _safe_div(sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1), sum(1 for t in y_true if t == 1))
    spec = _safe_div(sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0), sum(1 for t in y_true if t == 0))
    bacc = 0.5 * (sens + spec)
    cm = _binary_confusion(y_true, y_pred)
    tp, fp, fn = cm[1][1], cm[0][1], cm[1][0]
    prec_pos = _safe_div(tp, tp + fp)
    rec_pos = sens
    f1_pos = 0.0 if (prec_pos + rec_pos) == 0 else 2 * prec_pos * rec_pos / (prec_pos + rec_pos)
    tn = cm[0][0]
    prec_neg = _safe_div(tn, tn + fn)
    rec_neg = spec
    f1_neg = 0.0 if (prec_neg + rec_neg) == 0 else 2 * prec_neg * rec_neg / (prec_neg + rec_neg)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    n = len(y_true)
    po = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n else 0.0
    pyes = sum(y_true) / n if n else 0.0
    pred_yes = sum(y_pred) / n if n else 0.0
    pe = pyes * pred_yes + (1 - pyes) * (1 - pred_yes)
    kappa = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else 0.0
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n if n else 0.0
    try:
        from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

        sk_bacc = float(balanced_accuracy_score(y_true, y_pred))
        sk_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        sk_k = float(cohen_kappa_score(y_true, y_pred))
        bacc, macro_f1, kappa = sk_bacc, sk_f1, sk_k
    except ImportError:
        pass
    return {
        "accuracy": acc,
        "gold_yes_recall_or_sensitivity": sens,
        "gold_no_specificity": spec,
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "cohen_kappa": kappa,
        "confusion_matrix": cm,
        "abstain_unparsed": abstain,
    }


def _save_eval_artifacts(
    output_dir: str,
    *,
    config: dict,
    metrics: dict,
    samples: list[dict],
) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path_full = os.path.join(output_dir, f"eval_result_{ts}.json")
    path_cfg = os.path.join(output_dir, f"eval_config_{ts}.json")
    payload = {"config": config, "metrics": metrics, "samples": samples}
    with open(path_full, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(path_cfg, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    latest_full = os.path.join(output_dir, "eval_result_latest.json")
    latest_cfg = os.path.join(output_dir, "eval_config_latest.json")
    with open(latest_full, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(latest_cfg, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return path_full, path_cfg


def _build_prompt(human_text: str) -> str:
    conv = conv_templates["phi3_instruct"].copy()
    conv.messages = []
    conv.append_message(conv.roles[0], human_text)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="EEG yes/no VQA (HF  PEFT+EEG merge)")
    parser.add_argument("--model_path", type=str, required=True, help="HF ,  Stage2 PEFT adapter ")
    parser.add_argument(
        "--phi_base_model_path",
        type=str,
        default=None,
        help="PEFT : Phi-3 / LlavaPhi HF ( --model_name_or_path )",
    )
    parser.add_argument(
        "--eeg_hf_merge_dir",
        type=str,
        default=None,
        help=" model*.safetensors  HF ,  model.eeg_encoder.* / eeg_projector.* / global_eeg_projector.*(PEFT  Stage1.5 )",
    )
    parser.add_argument(
        "--test_json",
        type=str,
        required=True,
    )
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--eeg_manifest_path", type=str, default=_DEFAULT_EEG_MANIFEST)
    parser.add_argument("--eeg_encoder_checkpoint", type=str, default=_DEFAULT_EEG_ENCODER_CKPT)
    parser.add_argument("--output_dir", type=str, default=_DEFAULT_EVAL_OUTPUT_DIR)
    parser.add_argument("--untrained_eeg_projector", action="store_true")
    parser.add_argument(
        "--eeg_global_mode",
        type=str,
        default="auto",
        choices=("auto", "seq_only", "global_only", "global_plus_seq"),
        help=" eeg_global_mode;auto= checkpoint config",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=int(os.environ.get("EVAL_BATCH", os.environ.get("BATCH", "1"))),
        help=";EEG generate (>1 )",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=int(os.environ.get("EVAL_PROGRESS_EVERY", "50")),
        help=" N (0=,  tqdm)",
    )
    parser.add_argument("--eeg_routes_config", type=str, default=None, help="unified  JSON")
    parser.add_argument(
        "--eeg_route",
        type=str,
        default=None,
        help="unified route: epilepsy, mumtaz, gad7, phq9, or seed",
    )
    parser.add_argument(
        "--unified_eeg_lora",
        action="store_true",
        help="unified :initialize_eeg_routes + PEFT LoRA",
    )
    parser.add_argument(
        "--unified_lora_weights",
        type=str,
        default=None,
        help=":unified_eeg_lora_weights.bin ( PEFT adapter)",
    )
    args = parser.parse_args()

    conversation_lib.default_conversation = conv_templates["phi3_instruct"]
    if conversation_lib.default_conversation.version != "phi3":
        raise RuntimeError(" phi3")

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = _load_model_for_eval(args, torch_dtype, device)
    model.to(device)
    model.eval()

    if args.eeg_global_mode != "auto":
        model.config.eeg_global_mode = args.eeg_global_mode
    elif not getattr(model.config, "eeg_global_mode", None):
        model.config.eeg_global_mode = "seq_only"
    print(f"[EEG] eval eeg_global_mode={model.config.eeg_global_mode}")
    if int(args.eval_batch_size) > 1:
        print(
            f"[Eval][WARN] EEG  generate  batch>1, "
            f" eval_batch_size={args.eval_batch_size}, "
        )
    print("[Eval] mode=sequential (one sample per generate)")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    with open(args.test_json, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if args.max_samples is not None and args.max_samples > 0:
        rows = rows[: args.max_samples]

    n_total = len(rows)
    print(f"[Eval] start: {n_total} samples", flush=True)

    eval_manifest = _manifest_path_for_eval(args)
    label_mapping = _load_manifest_label_mapping(eval_manifest)
    class_names = _class_names_from_mapping(label_mapping)
    multiclass = _is_multiclass(label_mapping)
    print(f"[Eval] manifest={eval_manifest}")
    print(f"[Eval] task={'multiclass' if multiclass else 'binary'} classes={class_names}")

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None  # type: ignore

    per_sample = []
    failures = []
    y_true_parsed: list[int] = []
    y_pred_parsed: list[int] = []
    abstain = 0
    gold_yes_total = gold_yes_correct = gold_no_total = gold_no_correct = 0
    total = correct = 0

    row_iter = enumerate(rows)
    if tqdm is not None:
        row_iter = enumerate(tqdm(rows, total=n_total, desc="EEG eval", unit="sample"))

    for idx, row in row_iter:
        if tqdm is None and args.progress_every > 0 and idx > 0 and idx % args.progress_every == 0:
            parsed_so_far = total - abstain
            acc_so_far = correct / parsed_so_far if parsed_so_far else 0.0
            print(
                f"[Eval] {idx}/{n_total}  parsed={parsed_so_far}  acc={acc_so_far:.4f}",
                flush=True,
            )
        sid = row.get("id", "")
        gold = _gold_label_emotion(row, label_mapping) if multiclass else _gold_label(row)
        human_msg = ""
        for c in row.get("conversations", []):
            if c.get("from") == "human":
                human_msg = c.get("value", "")
                break
        eeg_rel = row.get("eeg")
        if not eeg_rel:
            raise ValueError(f" eeg : {sid}")
        arr = load_eeg_array(args.test_json, eeg_rel, manifest_path=eval_manifest)
        eeg = npy_to_eeg_encoder_batch(arr, device=device, dtype=torch.float32)

        active_route = args.eeg_route or row.get("route")
        if active_route:
            model.get_model()._active_eeg_route = active_route

        prompt = _build_prompt(human_msg)
        input_ids = tokenizer_eeg_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        out = model.generate(
            inputs=input_ids,
            eegs=eeg,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        reply, reply_raw = _decode_eeg_generate_output(tokenizer, out, input_ids, model)
        if multiclass:
            pred = _parse_pred_emotion(reply, class_names)
        else:
            pred = _parse_pred_yes_no_fixed(reply)

        if not multiclass:
            if gold == 1:
                gold_yes_total += 1
                if pred == 1:
                    gold_yes_correct += 1
            else:
                gold_no_total += 1
                if pred == 0:
                    gold_no_correct += 1

        total += 1
        match: bool | None
        if pred is None:
            abstain += 1
            match = None
            failures.append((sid, gold, pred, reply[:200]))
        else:
            y_true_parsed.append(gold)
            y_pred_parsed.append(pred)
            if pred == gold:
                correct += 1
                match = True
            else:
                match = False
                failures.append((sid, gold, pred, reply[:200]))

        per_sample.append(
            {
                "id": sid,
                "eeg": eeg_rel,
                "human": human_msg,
                "gold": gold,
                "reply": reply,
                "reply_raw": reply_raw,
                "pred": pred,
                "match": match,
            }
        )

    parsed = total - abstain
    acc = correct / parsed if parsed else 0.0
    if multiclass:
        ext = _extended_metrics_multiclass(y_true_parsed, y_pred_parsed, abstain, len(class_names))
        sens = spec = None
    else:
        sens = gold_yes_correct / gold_yes_total if gold_yes_total else None
        spec = gold_no_correct / gold_no_total if gold_no_total else None
        ext = _extended_metrics(y_true_parsed, y_pred_parsed, abstain)

    config_record = {
        "model_path": args.model_path,
        "phi_base_model_path": args.phi_base_model_path,
        "eeg_hf_merge_dir": args.eeg_hf_merge_dir,
        "test_json": args.test_json,
        "max_samples": args.max_samples,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "eeg_manifest_path": eval_manifest,
        "eeg_encoder_checkpoint": args.eeg_encoder_checkpoint,
        "output_dir": args.output_dir,
        "untrained_eeg_projector": bool(args.untrained_eeg_projector),
        "eeg_global_mode": getattr(model.config, "eeg_global_mode", None),
        "eval_batch_size": args.eval_batch_size,
        "progress_every": args.progress_every,
        "eval_time": datetime.now().isoformat(timespec="seconds"),
        "transformers_version": getattr(transformers, "__version__", ""),
        "torch_version": torch.__version__,
        "generate_attention_mask": "ones_like_input_ids",
        "generate_num_beams": 1,
    }
    metrics_record = {
        "samples": total,
        "parsed_yes_no": parsed,
        "abstain": abstain,
        "correct": correct,
        "accuracy": acc,
        "gold_yes_total": gold_yes_total,
        "gold_yes_correct": gold_yes_correct,
        "gold_yes_recall_or_sensitivity": sens,
        "gold_no_total": gold_no_total,
        "gold_no_correct": gold_no_correct,
        "gold_no_specificity": spec,
        "balanced_accuracy": ext["balanced_accuracy"],
        "macro_f1": ext["macro_f1"],
        "cohen_kappa": ext["cohen_kappa"],
        "confusion_matrix": ext["confusion_matrix"],
        "classes": class_names if multiclass else ["no", "yes"],
        "abstain_unparsed": ext["abstain_unparsed"],
    }

    path_full, path_cfg = _save_eval_artifacts(args.output_dir, config=config_record, metrics=metrics_record, samples=per_sample)

    print()
    title = "" if multiclass else "yes/no "
    print(f"======== EEG QA {title} ========")
    print(f"test_json      : {args.test_json}")
    print(f"model_path     : {args.model_path}")
    print(f"samples        : {total}")
    print(f"parsed         : {parsed}  (abstain: {abstain})")
    print(f"accuracy       : {acc:.4f}  ({correct}/{parsed})")
    print(f"balanced_acc   : {ext['balanced_accuracy']:.4f}")
    print(f"macro_f1       : {ext['macro_f1']:.4f}")
    print(f"cohen_kappa    : {ext['cohen_kappa']:.4f}")
    print(f"confusion_matrix: {ext['confusion_matrix']}")
    if not multiclass:
        print("--- (gold)---")
        print(
            f" ( yes):  {gold_yes_total} ,  yes  {gold_yes_correct} "
            + (f"  (/ {sens:.4f})" if sens is not None else "")
        )
        print(
            f" ( no):  {gold_no_total} ,  no  {gold_no_correct} "
            + (f"  ( {spec:.4f})" if spec is not None else "")
        )
    else:
        print(f"classes        : {class_names}")
    print("====================================")
    print(f"[save] : {path_full}")
    print(f"[save] config: {path_cfg}")

    if failures:
        show = min(15, len(failures))
        print(f"\nEnglish {show}  / (id, gold, pred, reply_prefix):")
        for t in failures[:show]:
            print(f"  {t[0]}  gold={t[1]}  pred={t[2]}  reply={t[3]!r}")


if __name__ == "__main__":
    main()
