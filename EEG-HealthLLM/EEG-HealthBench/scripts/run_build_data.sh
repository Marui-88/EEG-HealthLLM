#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EEG_DATA_ROOT="${EEG_DATA_ROOT:?Set EEG_DATA_ROOT to the processed EEG root}"
EEG_QA_DIR="${EEG_QA_DIR:-${HERE}/../qa}"

python3 -u "${HERE}/build_unified_5tasks.py" \
  --data-root "${EEG_DATA_ROOT}" \
  --out-dir "${EEG_QA_DIR}"
