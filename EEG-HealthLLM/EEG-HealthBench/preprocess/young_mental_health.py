#!/usr/bin/env python3
"""Preprocess the GAD-7 or PHQ-9 young-adult EEG MAT recordings."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

mne.set_log_level("WARNING")

ORIGINAL_FS = 128.0
TARGET_FS = 200.0
BANDPASS = (1.0, 45.0)
NOTCH_HZ = 50.0
EPOCH_SEC = 5.0
N_TIMES = int(TARGET_FS * EPOCH_SEC)

PREFIXES = {
    "gad7": {"ACSub": 0, "ASub": 1},
    "phq9": {"DCSub": 0, "DSub": 1},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(PREFIXES), required=True)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory containing one MAT file per subject.")
    parser.add_argument("--out", type=Path, required=True, help="Combined subject-level pickle output.")
    return parser.parse_args()


def label_from_name(path: Path, dataset: str) -> int:
    for prefix, label in PREFIXES[dataset].items():
        if path.name.startswith(prefix):
            return label
    raise ValueError(f"Unrecognized {dataset} filename prefix: {path.name}")


def pick_data_array(payload: dict) -> np.ndarray:
    arrays = []
    for key, value in payload.items():
        if key.startswith("__"):
            continue
        array = np.asarray(value)
        if array.ndim == 2:
            arrays.append((key, array))
    if len(arrays) != 1:
        names = [name for name, _ in arrays]
        raise ValueError(f"Expected exactly one two-dimensional EEG array, found: {names}")
    return arrays[0][1]


def preprocess_continuous(data_ct: np.ndarray) -> np.ndarray:
    info = mne.create_info(data_ct.shape[0], sfreq=ORIGINAL_FS, ch_types="eeg")
    raw = mne.io.RawArray(data_ct, info, verbose=False)
    raw.filter(BANDPASS[0], BANDPASS[1], verbose=False)
    raw.notch_filter(NOTCH_HZ, verbose=False)
    raw.resample(TARGET_FS, verbose=False)
    return raw.get_data().astype(np.float32)


def epoch_subject(data_ct: np.ndarray) -> np.ndarray:
    data_ct = preprocess_continuous(data_ct)
    n_channels, n_times = data_ct.shape
    n_epochs = n_times // N_TIMES
    if n_epochs < 1:
        raise ValueError(f"Too few samples after resampling: {n_times}")
    trimmed = data_ct[:, : n_epochs * N_TIMES]
    return trimmed.reshape(n_channels, n_epochs, N_TIMES).transpose(1, 0, 2).astype(np.float32)


def main() -> int:
    args = parse_args()
    raw_dir = args.raw_dir.expanduser().resolve()
    mat_files = sorted(raw_dir.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No MAT files found under: {raw_dir}")

    subject_ids: list[str] = []
    all_subject_data: list[np.ndarray] = []
    all_subject_labels: list[np.ndarray] = []

    for path in mat_files:
        label = label_from_name(path, args.dataset)
        raw_array = pick_data_array(loadmat(path))
        data_ct = raw_array.T if raw_array.shape[0] > raw_array.shape[1] else raw_array
        epochs = epoch_subject(data_ct)
        subject_ids.append(path.stem)
        all_subject_data.append(epochs)
        all_subject_labels.append(np.full(len(epochs), label, dtype=np.int64))
        print(f"[{args.dataset}] {path.name}: epochs={epochs.shape}, label={label}")

    payload = {
        "subject_ids": subject_ids,
        "all_subject_data": all_subject_data,
        "all_subject_labels": all_subject_labels,
        "meta": {
            "dataset": args.dataset,
            "original_fs": ORIGINAL_FS,
            "target_fs": TARGET_FS,
            "bandpass_hz": list(BANDPASS),
            "notch_hz": NOTCH_HZ,
            "epoch_sec": EPOCH_SEC,
            "n_times": N_TIMES,
            "n_subjects": len(subject_ids),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
