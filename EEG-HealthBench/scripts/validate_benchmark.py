#!/usr/bin/env python3
"""Validate the expected EEG-HealthBench QA file layout and sample counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qa-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "qa",
        help="Directory containing the benchmark QA JSON files.",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmark_spec.json",
        help="Benchmark specification JSON.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise TypeError(f"Expected a JSON list: {path}")
    return rows


def main() -> int:
    args = parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    qa_dir = args.qa_dir.expanduser().resolve()
    expected_train = 0

    for task, metadata in spec["tasks"].items():
        expected_train += int(metadata["expected_samples"]["train"])
        for split in ("val", "test"):
            path = qa_dir / f"{split}_{task}_eeg_qa.json"
            rows = load_rows(path)
            expected = int(metadata["expected_samples"][split])
            if len(rows) != expected:
                raise ValueError(f"{path}: got {len(rows)} rows, expected {expected}")
            if any(row.get("route") != task for row in rows):
                raise ValueError(f"{path}: route field does not match {task}")

    train_path = qa_dir / "train_unified_eeg_qa.json"
    train_rows = load_rows(train_path)
    if len(train_rows) != expected_train:
        raise ValueError(f"{train_path}: got {len(train_rows)} rows, expected {expected_train}")
    print(f"[ok] EEG-HealthBench QA layout validated: {qa_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
