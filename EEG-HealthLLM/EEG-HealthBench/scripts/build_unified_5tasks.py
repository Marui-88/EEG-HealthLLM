#!/usr/bin/env python3
"""Assemble the five EEG-HealthBench task splits into portable QA JSON files."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any


TASKS = {
    "epilepsy": {
        "directory": "epilepsy",
        "dataset": "chbmit_predefined",
        "task": "seizure_detection",
        "counts": {"train": 1782, "val": 442, "test": 496},
    },
    "mumtaz": {
        "directory": "mumtaz",
        "dataset": "mumtaz2017_predefined",
        "task": "mdd_detection",
        "counts": {"train": 4265, "val": 1427, "test": 1391},
    },
    "gad7": {
        "directory": "gad7",
        "dataset": "gad7_predefined",
        "task": "anxiety_detection",
        "counts": {"train": 1380, "val": 420, "test": 480},
    },
    "phq9": {
        "directory": "phq9",
        "dataset": "phq9_predefined",
        "task": "depression_detection",
        "counts": {"train": 1140, "val": 360, "test": 360},
    },
    "seed": {
        "directory": "seed",
        "dataset": "seed_predefined",
        "task": "emotion_3class",
        "counts": {"train": 36153, "val": 12051, "test": 12051},
    },
}


def read_json(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required fixed-split file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError(f"Expected a JSON list: {path}")
    return data


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def portable_eeg_path(eeg: str, source_json: Path, data_root: Path) -> str:
    if eeg.startswith("pkl:"):
        return eeg
    raw = Path(eeg)
    resolved = raw.resolve() if raw.is_absolute() else (source_json.parent / raw).resolve()
    try:
        return resolved.relative_to(data_root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"EEG path is outside EEG_DATA_ROOT and would expose a machine-specific path: {eeg}"
        ) from exc


def normalize_items(
    items: list[dict[str, Any]],
    *,
    route: str,
    metadata: dict[str, Any],
    source_json: Path,
    data_root: Path,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TypeError(f"Item {index} is not an object in {source_json}")
        if "eeg" not in item or "conversations" not in item:
            raise KeyError(f"Item {index} lacks eeg or conversations in {source_json}")
        row = dict(item)
        row["eeg"] = portable_eeg_path(str(row["eeg"]), source_json, data_root)
        row["route"] = route
        row["dataset"] = metadata["dataset"]
        row["task"] = metadata["task"]
        normalized.append(row)
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build EEG-HealthBench QA files from the fixed split for each task."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("EEG_DATA_ROOT"),
        help="Root containing the epilepsy, mumtaz, gad7, phq9, and seed task directories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "qa",
    )
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument(
        "--allow-count-mismatch",
        action="store_true",
        help="Allow exploratory data whose counts differ from the released fixed splits.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.data_root is None:
        raise SystemExit("Set EEG_DATA_ROOT or pass --data-root.")

    data_root = args.data_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(f"EEG_DATA_ROOT does not exist: {data_root}")

    all_train: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "version": "EEG-HealthBench-v1.0.0",
        "shuffle_seed": args.shuffle_seed,
        "tasks": {},
    }

    for route, metadata in TASKS.items():
        task_dir = data_root / metadata["directory"]
        task_stats: dict[str, Any] = {
            "directory": metadata["directory"],
            "dataset": metadata["dataset"],
        }
        for split in ("train", "val", "test"):
            source_json = task_dir / f"{split}_eeg_qa.json"
            rows = normalize_items(
                read_json(source_json),
                route=route,
                metadata=metadata,
                source_json=source_json,
                data_root=data_root,
            )
            expected = metadata["counts"][split]
            if len(rows) != expected and not args.allow_count_mismatch:
                raise ValueError(
                    f"Unexpected {route}/{split} count: got {len(rows)}, expected {expected}. "
                    "Verify that the released subject split was supplied."
                )
            task_stats[split] = len(rows)
            task_stats[f"{split}_labels"] = dict(
                sorted(Counter(str(row.get("label")) for row in rows).items())
            )
            if split == "train":
                all_train.extend(rows)
            else:
                write_json(out_dir / f"{split}_{route}_eeg_qa.json", rows)
        stats["tasks"][route] = task_stats

    random.Random(args.shuffle_seed).shuffle(all_train)
    write_json(out_dir / "train_unified_eeg_qa.json", all_train)
    stats["total_train"] = len(all_train)
    write_json(out_dir / "unified_data_stats.json", stats)

    print(f"[done] EEG-HealthBench QA files: {out_dir}")
    print(f"[done] unified training samples: {len(all_train)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
