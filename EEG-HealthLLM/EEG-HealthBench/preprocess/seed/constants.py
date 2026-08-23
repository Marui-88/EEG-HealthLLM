"""SEED preprocessing constants (5 s at 200 Hz, 50% overlap)."""
from __future__ import annotations

from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent
SEED_ROOT = (MODULE_ROOT.parent / "SEED").resolve()
RAW_EEG_DIR = SEED_ROOT / "Preprocessed_EEG"
LABEL_MAT = RAW_EEG_DIR / "label.mat"

OUT_ROOT = (MODULE_ROOT / "processed").resolve()
PER_SUBJECT_DIR = OUT_ROOT / "per_subject"
COMBINED_PKL = OUT_ROOT / "seed_preprocessed.pkl"
SUMMARY_JSON = OUT_ROOT / "preprocess_summary.json"

SFREQ = 200
WINDOW_SEC = 5.0
WINDOW_SAMPLES = int(SFREQ * WINDOW_SEC)
STEP_SAMPLES = WINDOW_SAMPLES // 2

N_CHANNELS = 62
N_TRIALS = 15
N_SUBJECTS = 15
N_SESSIONS_PER_SUBJECT = 3

# SEED raw trial labels: 1=positive, 0=neutral, -1=negative
RAW_TRIAL_LABELS = [1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]

# Released class mapping: 0=negative, 1=neutral, 2=positive
RAW_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
