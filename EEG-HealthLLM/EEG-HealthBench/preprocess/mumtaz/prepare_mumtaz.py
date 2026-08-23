#!/usr/bin/env python3
"""Run Mumtaz2017 preprocessing and save the subject-level cache."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from Mumtaz2017 import load_mumtaz2017, preprocess_info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    arrays, labels = load_mumtaz2017()
    payload = {
        "subject_ids": [str(index) for index in range(len(arrays))],
        "all_subject_data": arrays,
        "all_subject_labels": labels,
        "meta": {
            "dataset": "Mumtaz2017",
            "preprocess": preprocess_info,
            "n_subjects": len(arrays),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
