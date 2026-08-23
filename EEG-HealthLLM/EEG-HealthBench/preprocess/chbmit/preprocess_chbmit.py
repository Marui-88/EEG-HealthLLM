#!/usr/bin/env python3
"""Preprocess CHB-MIT EDF recordings into labeled 21 x 3000 EEG windows.

The released training configuration keeps seizure windows, excludes candidate
normal windows within 300 seconds of a seizure interval, and caps retained
normal windows using ``--neg-ratio 1.0``. Outputs are stored per patient as
``*_processed.pkl`` files for local downstream use.

The script is resumable: an item is skipped only when its manifest status is
``ok`` and its processed pickle already exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RAW = SCRIPT_DIR / "CHB-MIT-raw"
DEFAULT_OUT = SCRIPT_DIR / "processed"
DEFAULT_CSV = DEFAULT_RAW / "seizure_intervals.csv"


FS = 256
WIN_PTS = 3000
STRIDE_PTS = 2048  # 8 s @ 256 Hz,  449 /
N_CHANNELS = 21
SEIZURE_RATIO = 0.5
DEFAULT_EXCL_MARGIN_SEC = 0.0  # ; --excl-margin-sec 300
DEFAULT_SAMPLE_SEED = 42

#  preprocessing_CHB_MIT_dataset-main/config.toml picked_channels 
# preprocess_data.py: raw.pick(channels)   21 ,  [:21]
#  23  summary: P7-T7, T8-P8; T8-P8-0, FT10-T8
PICKED_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2",
    "FZ-CZ", "CZ-PZ", "T7-FT9", "FT9-FT10", "FT10-T8",
]

MANIFEST_NAME = "process_manifest.json"
SUMMARY_NAME = "process_summary.csv"
META_NAME = "dataset_meta.json"
VERIFY_VALUE_TOL = 1e-5

PAPER_BALANCED_SAMPLING = (
    " CHB-MIT EnglishsrcEnglish no, "
    ". EDF, , "
    " 5 ;"
    " EDF, , "
    ", ."
)


def _import_mne():
    try:
        import mne
        mne.set_log_level("ERROR")
        return mne
    except ImportError as e:
        raise ImportError(
            f" mne (python={sys.executable})\n"
            "  pip install mne\n"
            "  python3 -c \"import mne; print(mne.__version__)\""
        ) from e


def load_seizure_table(csv_path: Path) -> dict[str, list[tuple[float, float]]]:
    """file_stem -> [(start_sec, end_sec), ...]"""
    table: dict[str, list[tuple[float, float]]] = {}
    if not csv_path.exists():
        print(f":  {csv_path}, ")
        return table
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stem = (row.get("chb") or row.get("file") or "").strip()
            if not stem:
                continue
            stem = stem.replace(".edf", "")
            #  chb02_16+ ,  chb02_16.edf
            if stem.endswith("+"):
                stem = stem[:-1]
            try:
                start = float(row["start"])
                end = float(row["end"])
            except (KeyError, ValueError):
                continue
            if end <= start:
                continue
            table.setdefault(stem, []).append((start, end))
    return table


def iter_edf_relpaths(raw_root: Path) -> list[str]:
    records = raw_root / "RECORDS"
    paths: list[str] = []
    if records.exists():
        for line in records.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.endswith(".edf"):
                paths.append(line)
    if not paths:
        for edf in sorted(raw_root.glob("chb*/*.edf")):
            paths.append(f"{edf.parent.name}/{edf.name}")
    return paths


def _resolve_ch_index(
    want: str,
    ch_names: list[str],
    valid_indices: list[int],
    used: set[int],
) -> int:
    """ EDF ;T8-P8-0 ,  T8-P8."""
    want_u = want.strip().upper()
    candidates = ["T8-P8-0", "T8-P8"] if want_u == "T8-P8-0" else [want_u]
    for cand in candidates:
        for idx in valid_indices:
            if idx in used:
                continue
            if ch_names[idx].strip().upper() == cand:
                return idx
    raise KeyError(want)


def read_edf_21ch(edf_path: Path) -> tuple[np.ndarray, float]:
    mne = _import_mne()
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    sf = float(raw.info["sfreq"])
    ch_names = raw.ch_names
    valid_indices = [i for i, ch in enumerate(ch_names) if ch.strip() not in ("", "-")]

    used: set[int] = set()
    picked_idx: list[int] = []
    for want in PICKED_CHANNELS:
        picked_idx.append(_resolve_ch_index(want, ch_names, valid_indices, used))
        used.add(picked_idx[-1])

    data = raw.get_data(picks=picked_idx)
    if data.shape[0] != N_CHANNELS:
        raise ValueError(
            f" {N_CHANNELS},  {data.shape[0]} ({edf_path.name})"
        )
    if abs(sf - FS) > 1e-3:
        raise ValueError(f" {FS} Hz: {sf} ({edf_path.name})")
    return data.astype(np.float32), sf


def build_seizure_mask(n_samples: int, sf: float, seizures: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(n_samples, dtype=bool)
    for start, end in seizures:
        s_idx = max(0, int(start * sf))
        e_idx = min(n_samples, int(end * sf))
        if e_idx > s_idx:
            mask[s_idx:e_idx] = True
    return mask


def build_normal_exclusion_mask(
    n_samples: int,
    sf: float,
    seizures: list[tuple[float, float]],
    margin_sec: float,
) -> np.ndarray:
    """:[start - margin, end + margin]."""
    if margin_sec <= 0 or not seizures:
        return np.zeros(n_samples, dtype=bool)
    mask = np.zeros(n_samples, dtype=bool)
    duration_sec = n_samples / sf
    for start, end in seizures:
        ex_start = max(0.0, start - margin_sec)
        ex_end = min(duration_sec, end + margin_sec)
        s_idx = int(ex_start * sf)
        e_idx = min(n_samples, int(ex_end * sf))
        if e_idx > s_idx:
            mask[s_idx:e_idx] = True
    return mask


def window_overlaps_mask(seg_mask: np.ndarray) -> bool:
    return bool(np.any(seg_mask))


def normalize_window(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x)))
    if peak > 1e-9:
        x = x / peak
    return np.clip(x, -1.0, 1.0)


def stable_file_seed(base_seed: int, file_stem: str) -> int:
    """ EDF ."""
    digest = hashlib.md5(file_stem.encode("utf-8")).hexdigest()[:8]
    return base_seed + int(digest, 16) % 100_000


def slice_file(
    data: np.ndarray,
    sf: float,
    seizures: list[tuple[float, float]],
    neg_ratio: float | None = None,
    excl_margin_sec: float = DEFAULT_EXCL_MARGIN_SEC,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    file_stem: str = "",
) -> list[tuple[np.ndarray, int]]:
    n_samples = data.shape[1]
    win_pts = WIN_PTS
    stride = STRIDE_PTS
    if n_samples < win_pts:
        return []

    seiz_mask = build_seizure_mask(n_samples, sf, seizures)
    excl_mask = build_normal_exclusion_mask(n_samples, sf, seizures, excl_margin_sec)
    seizure_samples: list[tuple[np.ndarray, int]] = []
    normal_samples: list[tuple[np.ndarray, int]] = []

    cursor = 0
    while cursor <= n_samples - win_pts:
        window = data[:, cursor : cursor + win_pts]
        if np.max(np.abs(window)) <= 1e-9:
            cursor += stride
            continue
        window = normalize_window(window.copy())
        seg_seiz = seiz_mask[cursor : cursor + win_pts]
        is_seizure = float(np.mean(seg_seiz)) > SEIZURE_RATIO
        if is_seizure:
            seizure_samples.append((window, 1))
        else:
            seg_excl = excl_mask[cursor : cursor + win_pts]
            if not window_overlaps_mask(seg_excl):
                normal_samples.append((window, 0))
        cursor += stride

    n_pos = len(seizure_samples)
    n_neg_pool = len(normal_samples)
    if neg_ratio is not None:
        if n_pos == 0:
            normal_samples = []
        else:
            n_neg_keep = int(n_pos * neg_ratio)
            if n_neg_keep <= 0:
                normal_samples = []
            elif n_neg_pool > n_neg_keep:
                file_seed = stable_file_seed(sample_seed, file_stem or "default")
                rng = np.random.default_rng(file_seed)
                idx = rng.choice(n_neg_pool, size=n_neg_keep, replace=False)
                normal_samples = [normal_samples[i] for i in sorted(idx)]

    return seizure_samples + normal_samples


def output_pkl_path(out_root: Path, rel_edf: str) -> Path:
    # chb08/chb08_02.edf -> processed/chb08/chb08_02_processed.pkl
    parts = Path(rel_edf)
    patient = parts.parent.name
    stem = parts.stem
    return out_root / patient / f"{stem}_processed.pkl"


def load_manifest(out_root: Path) -> dict:
    path = out_root / MANIFEST_NAME
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(out_root: Path, manifest: dict) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    path = out_root / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def process_one(
    raw_root: Path,
    out_root: Path,
    rel_edf: str,
    seizure_table: dict[str, list[tuple[float, float]]],
    neg_ratio: float | None = None,
    excl_margin_sec: float = DEFAULT_EXCL_MARGIN_SEC,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> dict:
    edf_path = raw_root / rel_edf
    out_path = output_pkl_path(out_root, rel_edf)
    stem = Path(rel_edf).stem

    if not edf_path.exists():
        return {"status": "error", "reason": f"missing: {edf_path}"}

    seizures = seizure_table.get(stem, [])
    # balanced : EDF ;( EDF  30% normal)
    #  build train JSON  full_pool , .
    if neg_ratio is not None and not seizures:
        return {"status": "skipped", "reason": "no seizure interval (neg_ratio mode)"}

    t0 = time.time()
    data, sf = read_edf_21ch(edf_path)
    samples = slice_file(
        data,
        sf,
        seizures,
        neg_ratio=neg_ratio,
        excl_margin_sec=excl_margin_sec,
        sample_seed=sample_seed,
        file_stem=stem,
    )
    if not samples:
        return {"status": "error", "reason": "no windows ( neg_ratio  normal?)"}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)

    n1 = sum(1 for _, y in samples if y == 1)
    n0 = sum(1 for _, y in samples if y == 0)
    elapsed = time.time() - t0
    return {
        "status": "ok",
        "out": str(out_path),
        "sfreq": sf,
        "n_total": len(samples),
        "n1": n1,
        "n0": n0,
        "neg_ratio": neg_ratio,
        "excl_margin_sec": excl_margin_sec,
        "sample_seed": sample_seed,
        "seizure_intervals": len(seizures),
        "elapsed_sec": round(elapsed, 2),
    }


def _max_pairwise_diff(
    a: list[tuple[np.ndarray, int]],
    b: list[tuple[np.ndarray, int]],
) -> float:
    diffs: list[float] = []
    for (xa, ya), (xb, yb) in zip(a, b):
        if ya != yb:
            diffs.append(float("inf"))
        else:
            diffs.append(float(np.max(np.abs(xa - xb))))
    return max(diffs) if diffs else 0.0


def verify_against_chb08(out_root: Path, ref_root: Path) -> int:
    if not ref_root.is_dir():
        print(f": {ref_root}")
        return 1
    ref_pkls = sorted(ref_root.glob("*_processed.pkl"))
    if not ref_pkls:
        print(f" pkl: {ref_root}")
        return 1
    print(f" {len(ref_pkls)}  chb08  (ref vs )...")
    ok = 0
    for ref in ref_pkls:
        stem = ref.stem.replace("_processed", "")
        new = out_root / "chb08" / ref.name
        if not new.exists():
            print(f"  [] {new.name}")
            continue
        with ref.open("rb") as f:
            a = pickle.load(f)
        with new.open("rb") as f:
            b = pickle.load(f)
        na1, nb1 = sum(1 for _, y in a if y == 1), sum(1 for _, y in b if y == 1)
        na0, nb0 = sum(1 for _, y in a if y == 0), sum(1 for _, y in b if y == 0)
        shape_ok = (
            len(a) == len(b)
            and a[0][0].shape == b[0][0].shape == (N_CHANNELS, WIN_PTS)
        )
        count_ok = na1 == nb1 and na0 == nb0
        max_diff = _max_pairwise_diff(a, b) if shape_ok and len(a) == len(b) else float("inf")
        value_ok = max_diff < VERIFY_VALUE_TOL
        tag = "OK" if shape_ok and count_ok and value_ok else "DIFF"
        if tag == "OK":
            ok += 1
        print(
            f"  [{tag}] {ref.name}: n1 {na1}/{nb1} n0 {na0}/{nb0} "
            f"total {len(a)}/{len(b)} max_diff={max_diff:.6g}"
        )
    print(f": {ok}/{len(ref_pkls)}")
    return 0 if ok == len(ref_pkls) else 1


def save_patient_summary(out_root: Path, manifest: dict) -> dict[str, int]:
    """ patient  manifest,  process_summary.csv.."""
    rows: dict[str, dict[str, int]] = {}
    global_stats = {"n_files_ok": 0, "n_files_skip": 0, "n_files_err": 0, "n1": 0, "n0": 0}
    for rel, info in manifest.items():
        patient = Path(rel).parent.name
        row = rows.setdefault(
            patient,
            {"n_files_ok": 0, "n_files_skip": 0, "n_files_err": 0, "n_total": 0, "n1": 0, "n0": 0},
        )
        status = info.get("status")
        if status == "ok":
            row["n_files_ok"] += 1
            global_stats["n_files_ok"] += 1
            row["n_total"] += int(info.get("n_total", 0))
            row["n1"] += int(info.get("n1", 0))
            row["n0"] += int(info.get("n0", 0))
            global_stats["n1"] += int(info.get("n1", 0))
            global_stats["n0"] += int(info.get("n0", 0))
        elif status == "skipped":
            row["n_files_skip"] += 1
            global_stats["n_files_skip"] += 1
        elif status == "error":
            row["n_files_err"] += 1
            global_stats["n_files_err"] += 1

    summary_path = out_root / SUMMARY_NAME
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient", "n_files_ok", "n_files_skip", "n_files_err",
                "n_total", "n1", "n0",
            ],
        )
        writer.writeheader()
        for patient in sorted(rows):
            writer.writerow({"patient": patient, **rows[patient]})

    print(" patient :")
    print(
        f"  {'patient':<8} {'ok':>4} {'skip':>4} {'err':>4} "
        f"{'total':>8} {'n1':>6} {'n0':>8}"
    )
    for patient in sorted(rows):
        r = rows[patient]
        print(
            f"  {patient:<8} {r['n_files_ok']:>4} {r['n_files_skip']:>4} {r['n_files_err']:>4} "
            f"{r['n_total']:>8} {r['n1']:>6} {r['n0']:>8}"
        )
    n1, n0 = global_stats["n1"], global_stats["n0"]
    ratio = f"{n0 / n1:.2f}:1" if n1 > 0 else "n/a"
    print(f"  : n1={n1} n0={n0}  no:yes~{ratio}")
    print(f"  summary: {summary_path}")
    return global_stats


def infer_dataset_role(neg_ratio: float | None, excl_margin_sec: float) -> str:
    if neg_ratio is not None:
        return "balanced_training"
    if excl_margin_sec <= 0:
        return "full_pool"
    return "custom"


def save_dataset_meta(
    out_root: Path,
    *,
    neg_ratio: float | None,
    excl_margin_sec: float,
    sample_seed: int,
    global_stats: dict[str, int],
) -> None:
    role = infer_dataset_role(neg_ratio, excl_margin_sec)
    meta = {
        "dataset_role": role,
        "neg_ratio": neg_ratio,
        "excl_margin_sec": excl_margin_sec,
        "sample_seed": sample_seed,
        "n_files_ok": global_stats["n_files_ok"],
        "n_files_skip": global_stats["n_files_skip"],
        "n_files_err": global_stats["n_files_err"],
        "n1_total": global_stats["n1"],
        "n0_total": global_stats["n0"],
        "intended_use": {
            "full_pool": "natural distribution test, specificity, false-positive analysis, flexible resampling",
            "balanced_training": "LLM yes/no balanced fine-tuning",
            "custom": "review parameters before use",
        }.get(role, "custom"),
        "paper_balanced_sampling_note": PAPER_BALANCED_SAMPLING if role == "balanced_training" else "",
        "downstream_hint": (
            "balanced ; full_pool  natural distribution test."
            " 70/30 / EDF  normal,  build train JSON ."
        ),
    }
    meta_path = out_root / META_NAME
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  meta: {meta_path}  role={role}")


def print_balanced_reminder(out_root: Path) -> None:
    print("-" * 60)
    print(" [balanced_training]:")
    print("  - This output is intended for balanced yes/no training only.")
    print("  - Use processed_full for natural-distribution testing.")
    print("  - Sample non-seizure EDF windows from full_pool when needed.")
    print(f"  - Metadata: {out_root / META_NAME}")
    print("-" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="CHB-MIT EDF to labeled processed.pkl windows")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seizure-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--patient", type=str, default="", help=" chb08 , ")
    parser.add_argument("--force", action="store_true", help=" pkl")
    parser.add_argument("--verify-chb08", action="store_true", help=" /chb08 ")
    parser.add_argument("--ref-chb08", type=Path, default=None)
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=None,
        help=" EDF  normal  = n1 * neg_ratio; eligible normal",
    )
    parser.add_argument(
        "--excl-margin-sec",
        type=float,
        default=DEFAULT_EXCL_MARGIN_SEC,
        help="(); 0,  300",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="normal ",
    )
    args = parser.parse_args()

    if args.verify_chb08:
        if args.ref_chb08 is None:
            parser.error("--verify-chb08 requires --ref-chb08 /path/to/reference/chb08")
        ref = args.ref_chb08.resolve()
        if not ref.is_dir():
            parser.error(f"Reference directory not found: {ref}")
        return verify_against_chb08(args.out_root, ref)

    raw_root = args.raw_root.resolve()
    out_root = args.out_root.resolve()
    if not raw_root.is_dir():
        print(f": {raw_root}")
        return 1

    out_root.mkdir(parents=True, exist_ok=True)
    seizure_table = load_seizure_table(args.seizure_csv.resolve())
    manifest = load_manifest(out_root)

    patients = [p.strip() for p in args.patient.split(",") if p.strip()]
    all_edfs = iter_edf_relpaths(raw_root)
    if patients:
        all_edfs = [p for p in all_edfs if Path(p).parent.name in patients]

    print("=" * 60)
    print("CHB-MIT -> processed.pkl")
    print(f"  : {raw_root}")
    print(f"  : {out_root}")
    print(f"  : {args.seizure_csv}")
    print(f"  : {WIN_PTS}   : {STRIDE_PTS}   : {N_CHANNELS}")
    neg_desc = " eligible" if args.neg_ratio is None else f"n1x{args.neg_ratio},  EDF "
    print(f"  normal : neg_ratio={neg_desc}  excl_margin={args.excl_margin_sec}s")
    print(f"   EDF: {len(all_edfs)}  (:  ok  --force )")
    print(f"  python: {sys.executable}")
    print("=" * 60)

    done = skip = err = 0
    for i, rel in enumerate(all_edfs, 1):
        prev = manifest.get(rel, {})
        out_path = output_pkl_path(out_root, rel)
        if (
            not args.force
            and prev.get("status") == "ok"
            and out_path.exists()
        ):
            skip += 1
            if i % 50 == 0 or i == len(all_edfs):
                print(f"[{i}/{len(all_edfs)}] (): {rel}")
            continue

        print(f"[{i}/{len(all_edfs)}] : {rel} ...", flush=True)
        try:
            info = process_one(
                raw_root,
                out_root,
                rel,
                seizure_table,
                neg_ratio=args.neg_ratio,
                excl_margin_sec=args.excl_margin_sec,
                sample_seed=args.sample_seed,
            )
        except Exception as e:
            info = {"status": "error", "reason": str(e)}
            print(f"  : {e}")

        manifest[rel] = info
        save_manifest(out_root, manifest)

        if info["status"] == "ok":
            done += 1
            print(
                f"  -> ok n1={info['n1']} n0={info['n0']} "
                f"total={info['n_total']} ({info['elapsed_sec']}s)"
            )
        elif info["status"] == "skipped":
            skip += 1
            print(f"  -> skip: {info.get('reason', '')}")
        else:
            err += 1
            print(f"  -> {info.get('reason', info)}")

    print("=" * 60)
    print(f":  {done}   {skip}   {err}")
    print(f"manifest: {out_root / MANIFEST_NAME}")
    global_stats = save_patient_summary(out_root, manifest)
    save_dataset_meta(
        out_root,
        neg_ratio=args.neg_ratio,
        excl_margin_sec=args.excl_margin_sec,
        sample_seed=args.sample_seed,
        global_stats=global_stats,
    )
    if args.neg_ratio is not None:
        print_balanced_reminder(out_root)
    elif infer_dataset_role(None, args.excl_margin_sec) == "full_pool":
        print(" [full_pool]:  EDF normal,  natural distribution test /  JSON .")
    print("=" * 60)
    return 0 if err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
