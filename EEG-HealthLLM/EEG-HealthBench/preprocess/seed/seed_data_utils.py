"""Utilities to load SEED Preprocessed_EEG and slide 5 s windows."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.io import loadmat

from constants import (
    CLASS_NAMES,
    LABEL_MAT,
    N_TRIALS,
    RAW_EEG_DIR,
    RAW_TO_CLASS,
    RAW_TRIAL_LABELS,
    STEP_SAMPLES,
    WINDOW_SAMPLES,
)

SESSION_RE = re.compile(r"^(\d+)_(\d{8})\.mat$")
TRIAL_KEY_RE = re.compile(r"^(.+)_eeg(\d+)$")


def discover_trial_keys(mat_dict: dict) -> List[str]:
    """Return sorted trial keys like xxx_eeg1..15 (prefix varies by subject)."""
    pairs = []
    for key in mat_dict:
        if key.startswith("__"):
            continue
        match = TRIAL_KEY_RE.match(key)
        if match:
            pairs.append((int(match.group(2)), key))
    if not pairs:
        raise KeyError("No *_eegN trial keys found in mat file")
    pairs.sort(key=lambda x: x[0])
    keys = [k for _, k in pairs]
    if len(keys) != N_TRIALS:
        raise ValueError(f"Expected {N_TRIALS} trials, got {len(keys)}: {keys}")
    return keys


def load_trial_labels(label_mat: Path | None = None) -> np.ndarray:
    """Return shape (15,) int labels mapped to 0/1/2."""
    path = Path(label_mat or LABEL_MAT)
    mat = loadmat(str(path))
    raw = mat["label"].reshape(-1).astype(int).tolist()
    if raw != RAW_TRIAL_LABELS:
        # tolerate numeric drift; still map by position
        if len(raw) != N_TRIALS:
            raise ValueError(f"Expected {N_TRIALS} trial labels, got {len(raw)} from {path}")
    return np.array([RAW_TO_CLASS[int(v)] for v in raw], dtype=np.int64)


def list_session_mats(raw_dir: Path | None = None) -> List[Path]:
    raw_dir = Path(raw_dir or RAW_EEG_DIR)
    mats = sorted(
        p for p in raw_dir.glob("*.mat") if p.name != "label.mat" and SESSION_RE.match(p.name)
    )
    if not mats:
        raise FileNotFoundError(f"No session .mat files under {raw_dir}")
    return mats


def group_sessions_by_subject(session_mats: List[Path]) -> Dict[int, List[Path]]:
    grouped: Dict[int, List[Path]] = defaultdict(list)
    for path in session_mats:
        match = SESSION_RE.match(path.name)
        if not match:
            continue
        subject_id = int(match.group(1))
        grouped[subject_id].append(path)
    for sid in grouped:
        grouped[sid] = sorted(grouped[sid], key=lambda p: p.name)
    return dict(sorted(grouped.items()))


def sliding_windows(trial_ct: np.ndarray, win: int, step: int) -> np.ndarray:
    """
    trial_ct: (n_channels, n_times)
    returns: (n_windows, n_channels, win) float32
    """
    if trial_ct.ndim != 2:
        raise ValueError(f"Expected (C,T), got {trial_ct.shape}")
    n_ch, n_t = trial_ct.shape
    if n_t < win:
        return np.empty((0, n_ch, win), dtype=np.float32)
    starts = range(0, n_t - win + 1, step)
    chunks = [trial_ct[:, s : s + win].astype(np.float32) for s in starts]
    return np.stack(chunks, axis=0)


def load_session_epochs(session_mat: Path, trial_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Load one session mat -> (n_epochs, 62, 1000), (n_epochs,) class labels."""
    mat = loadmat(str(session_mat))
    trial_keys = discover_trial_keys(mat)
    epochs_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []

    for idx, key in enumerate(trial_keys):
        trial = np.asarray(mat[key], dtype=np.float32)
        windows = sliding_windows(trial, WINDOW_SAMPLES, STEP_SAMPLES)
        if windows.size == 0:
            continue
        cls = int(trial_labels[idx])
        epochs_list.append(windows)
        labels_list.append(np.full((windows.shape[0],), cls, dtype=np.int64))

    if not epochs_list:
        raise ValueError(f"No windows extracted from {session_mat}")

    epochs = np.concatenate(epochs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    return epochs, labels


def process_subject(
    subject_id: int,
    session_mats: List[Path],
    trial_labels: np.ndarray,
) -> dict:
    """Concatenate all sessions for one subject."""
    all_epochs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    session_names: List[str] = []

    for session_mat in session_mats:
        print(f"    session {session_mat.name} ...", flush=True)
        epochs, labels = load_session_epochs(session_mat, trial_labels)
        all_epochs.append(epochs)
        all_labels.append(labels)
        session_names.append(session_mat.name)

    subject_epochs = np.concatenate(all_epochs, axis=0)
    subject_labels = np.concatenate(all_labels, axis=0)

    class_counts = {
        CLASS_NAMES[c]: int((subject_labels == c).sum()) for c in sorted(CLASS_NAMES)
    }

    return {
        "subject_id": subject_id,
        "sessions": session_names,
        "epochs": subject_epochs,
        "labels": subject_labels,
        "n_epochs": int(subject_epochs.shape[0]),
        "epoch_shape": [int(subject_epochs.shape[1]), int(subject_epochs.shape[2])],
        "class_counts": class_counts,
    }
