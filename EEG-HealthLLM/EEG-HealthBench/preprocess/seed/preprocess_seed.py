#!/usr/bin/env python3
"""
SEED Preprocessed_EEG -> per-subject pkl + combined mumtaz-style pkl.

Window: 5 s = 1000 samples @ 200 Hz
Step:   2.5 s = 500 samples (50% overlap)

Output layout:
  /
    per_subject/subject_01.pkl ... subject_15.pkl
    seed_preprocessed.pkl
    preprocess_summary.json

Each subject pkl:
  {subject_id, sessions, epochs (N,62,1000), labels (N,), ...}

Combined pkl:
  {all_subject_data: list[(N,62,1000)], all_subject_labels: list[(N,)], meta: {...}}
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from constants import (
    CLASS_NAMES,
    COMBINED_PKL,
    N_CHANNELS,
    N_SESSIONS_PER_SUBJECT,
    N_SUBJECTS,
    OUT_ROOT,
    PER_SUBJECT_DIR,
    RAW_EEG_DIR,
    SFREQ,
    STEP_SAMPLES,
    SUMMARY_JSON,
    WINDOW_SAMPLES,
    WINDOW_SEC,
)
from seed_data_utils import (
    group_sessions_by_subject,
    list_session_mats,
    load_trial_labels,
    process_subject,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess SEED Preprocessed_EEG recordings")
    p.add_argument("--raw-dir", type=Path, default=RAW_EEG_DIR)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    p.add_argument(
        "--subjects",
        type=int,
        nargs="*",
        default=None,
        help="Optional subject ids to process (default: all found)",
    )
    return p.parse_args()


def save_subject_pkl(out_dir: Path, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = int(payload["subject_id"])
    out_path = out_dir / f"subject_{sid:02d}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def main() -> int:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    out_root = args.out_root.resolve()
    per_subject_dir = out_root / "per_subject"
    combined_pkl = out_root / COMBINED_PKL.name
    summary_json = out_root / SUMMARY_JSON.name

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw SEED dir not found: {raw_dir}")

    if combined_pkl.is_file() and not args.force:
        print(f"[skip] combined pkl exists: {combined_pkl} (use --force to rebuild)")
        return 0

    t0 = time.time()
    trial_labels = load_trial_labels(raw_dir / "label.mat")
    session_mats = list_session_mats(raw_dir)
    grouped = group_sessions_by_subject(session_mats)

    if len(grouped) != N_SUBJECTS:
        print(f"[warn] expected {N_SUBJECTS} subjects, found {len(grouped)}")

    subject_ids = sorted(grouped.keys())
    if args.subjects:
        wanted = set(args.subjects)
        subject_ids = [s for s in subject_ids if s in wanted]

    all_subject_data: list[np.ndarray] = []
    all_subject_labels: list[np.ndarray] = []
    subject_summaries = []

    for sid in subject_ids:
        sessions = grouped[sid]
        if len(sessions) != N_SESSIONS_PER_SUBJECT:
            print(f"[warn] subject {sid}: expected {N_SESSIONS_PER_SUBJECT} sessions, got {len(sessions)}")

        subj_path = per_subject_dir / f"subject_{sid:02d}.pkl"
        if subj_path.is_file() and not args.force:
            with open(subj_path, "rb") as f:
                payload = pickle.load(f)
            print(f"[load] subject {sid:02d} from cache {subj_path.name} epochs={payload['n_epochs']}")
        else:
            print(f"[proc] subject {sid:02d}: loading {len(sessions)} sessions ...", flush=True)
            payload = process_subject(sid, sessions, trial_labels)
            subj_path = save_subject_pkl(per_subject_dir, payload)
            print(
                f"[save] subject {sid:02d} sessions={len(sessions)} "
                f"epochs={payload['n_epochs']} -> {subj_path.name}",
                flush=True,
            )

        all_subject_data.append(payload["epochs"])
        all_subject_labels.append(payload["labels"])
        subject_summaries.append(
            {
                "subject_id": sid,
                "sessions": payload["sessions"],
                "n_epochs": payload["n_epochs"],
                "class_counts": payload["class_counts"],
                "pkl": str(subj_path.relative_to(out_root)),
            }
        )

    meta = {
        "dataset": "SEED",
        "source": "Preprocessed_EEG",
        "sfreq_hz": SFREQ,
        "window_sec": WINDOW_SEC,
        "window_samples": WINDOW_SAMPLES,
        "step_samples": STEP_SAMPLES,
        "overlap": "50%",
        "n_channels": N_CHANNELS,
        "n_times": WINDOW_SAMPLES,
        "n_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "n_subjects": len(subject_ids),
        "label_mapping": {"raw": "1=positive,0=neutral,-1=negative", "class": CLASS_NAMES},
        "format": "all_subject_data[i] -> (n_epochs, n_channels, n_times)",
    }

    combined = {
        "all_subject_data": all_subject_data,
        "all_subject_labels": all_subject_labels,
        "meta": meta,
    }

    out_root.mkdir(parents=True, exist_ok=True)
    with open(combined_pkl, "wb") as f:
        pickle.dump(combined, f, protocol=pickle.HIGHEST_PROTOCOL)

    total_epochs = int(sum(x.shape[0] for x in all_subject_data))
    summary = {
        "combined_pkl": str(combined_pkl),
        "n_subjects": len(subject_ids),
        "total_epochs": total_epochs,
        "epoch_shape": [N_CHANNELS, WINDOW_SAMPLES],
        "subjects": subject_summaries,
        "elapsed_sec": round(time.time() - t0, 2),
        "meta": meta,
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] subjects={len(subject_ids)} total_epochs={total_epochs}")
    print(f"  combined: {combined_pkl}")
    print(f"  summary:  {summary_json}")
    print(f"  elapsed:  {summary['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
