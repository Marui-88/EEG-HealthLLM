"""
EEG-HealthLLM dataset utilities for EEG .npy files and indexed pkl files.

.npy  [C, T];EEGEncoder  [B, 1, C, T].
pkl (manifest.eeg_format=pkl_index):`pkl:{split}:{idx:06d}`,  `pkl:train:000123`.
"""
from __future__ import annotations

import json
import os
import pickle
import re
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

_PKL_CACHE: Dict[str, "EegPklIndexSource"] = {}


def resolve_eeg_path(json_file_path: str, rel_eeg: str) -> str:
    """
    Resolve a portable EEG path. Public QA files store paths relative to
    EEG_DATA_ROOT; legacy files remain resolvable relative to the JSON file.
    """
    if os.path.isabs(rel_eeg):
        return rel_eeg
    data_root = os.environ.get("EEG_DATA_ROOT")
    if data_root:
        return os.path.join(os.path.abspath(data_root), rel_eeg)
    json_dir = os.path.dirname(os.path.abspath(json_file_path))
    return os.path.join(json_dir, rel_eeg)


def load_eeg_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f" .npy  [C,T],  shape={arr.shape} ({path})")
    return arr


def npy_to_eeg_encoder_batch(
    arr: np.ndarray,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    [C, T] -> [1, 1, C, T], .
    DataLoader  batch  [B, 1, C, T],  EEGEncoder.
    """
    x = torch.as_tensor(arr, dtype=dtype, device=device)
    if x.ndim != 2:
        raise ValueError(f" arr  [C,T],  {tuple(x.shape)}")
    return x.unsqueeze(0).unsqueeze(0)


class EegPklIndexSource:
    """ pkl + manifest  `pkl:split:idx`  z-score  EEG ."""

    def __init__(self, manifest_path: str):
        manifest_path = os.path.abspath(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("eeg_format") != "pkl_index":
            raise ValueError(f"manifest  pkl_index: {manifest_path}")
        pkl_path = manifest.get("eeg_source")
        if pkl_path and not os.path.isabs(pkl_path):
            data_root = os.environ.get("EEG_DATA_ROOT")
            if data_root:
                pkl_path = os.path.join(os.path.abspath(data_root), pkl_path)
            else:
                pkl_path = os.path.join(os.path.dirname(manifest_path), pkl_path)
        if not pkl_path or not os.path.isfile(pkl_path):
            raise FileNotFoundError(f"eeg_source pkl : {pkl_path!r}")
        zscore = manifest.get("zscore") or {}
        mean = np.asarray(zscore.get("mean_per_channel"), dtype=np.float32)
        std = np.asarray(zscore.get("std_per_channel"), dtype=np.float32)
        if mean.ndim != 1 or std.ndim != 1:
            raise ValueError("manifest.zscore  mean_per_channel / std_per_channel ")
        std = np.maximum(std, 1e-8)

        with open(pkl_path, "rb") as f:
            payload = pickle.load(f)
        split_map = {
            "train": (payload["train_x"], payload["train_y"]),
            "val": (payload["val_x"], payload["val_y"]),
            "test": (payload["test_x"], payload["test_y"]),
        }
        self.manifest_path = manifest_path
        self.pkl_path = pkl_path
        self.mean = mean
        self.std = std
        self.split_map = split_map

    def _normalize(self, epoch: np.ndarray) -> np.ndarray:
        x = epoch.astype(np.float32)
        return ((x - self.mean[:, None]) / self.std[:, None]).astype(np.float32)

    def load(self, rel_eeg: str) -> np.ndarray:
        m = re.fullmatch(r"pkl:(train|val|test):(\d+)", rel_eeg)
        if not m:
            raise ValueError(f" pkl : {rel_eeg!r}")
        split, idx_s = m.group(1), int(m.group(2))
        x_arr, _y_arr = self.split_map[split]
        if idx_s < 0 or idx_s >= len(x_arr):
            raise IndexError(f"pkl : {rel_eeg} (len={len(x_arr)})")
        epoch = np.asarray(x_arr[idx_s])
        if epoch.ndim != 2:
            raise ValueError(f" epoch [C,T],  {epoch.shape} ({rel_eeg})")
        return self._normalize(epoch)


def get_pkl_index_source(manifest_path: Optional[str]) -> Optional[EegPklIndexSource]:
    if not manifest_path:
        return None
    manifest_path = os.path.abspath(manifest_path)
    if manifest_path not in _PKL_CACHE:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("eeg_format") != "pkl_index":
            return None
        _PKL_CACHE[manifest_path] = EegPklIndexSource(manifest_path)
    return _PKL_CACHE[manifest_path]


def load_eeg_array(
    json_file_path: str,
    rel_eeg: str,
    *,
    manifest_path: Optional[str] = None,
    json_base_dir: Optional[str] = None,
) -> np.ndarray:
    if rel_eeg.startswith("pkl:"):
        src = get_pkl_index_source(manifest_path)
        if src is None:
            raise ValueError(f"pkl  eeg_manifest_path,  manifest.eeg_format=pkl_index: {rel_eeg}")
        return src.load(rel_eeg)
    if json_base_dir:
        npy_path = os.path.join(json_base_dir, rel_eeg)
    else:
        npy_path = resolve_eeg_path(json_file_path, rel_eeg)
    return load_eeg_npy(npy_path)


def load_eeg_tensor(
    json_file_path: str,
    rel_eeg: str,
    *,
    manifest_path: Optional[str] = None,
    json_base_dir: Optional[str] = None,
) -> torch.Tensor:
    arr = load_eeg_array(
        json_file_path,
        rel_eeg,
        manifest_path=manifest_path,
        json_base_dir=json_base_dir,
    )
    return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)


def load_npy_as_eeg_encoder_input(
    json_file_path: str,
    rel_eeg: str,
    device: Union[str, torch.device] = "cpu",
    *,
    manifest_path: Optional[str] = None,
    json_base_dir: Optional[str] = None,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
     JSON  pkl  EEG,  ([1,1,C,T], (C,T)).
    """
    arr = load_eeg_array(
        json_file_path,
        rel_eeg,
        manifest_path=manifest_path,
        json_base_dir=json_base_dir,
    )
    c, t = int(arr.shape[0]), int(arr.shape[1])
    return npy_to_eeg_encoder_batch(arr, device=device), (c, t)
