#!/usr/bin/env bash
# Evaluate one fixed-split task with the released EEG-HealthLLM weights.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/.." && pwd)"
MODEL_ROOT="${REPO_ROOT}/src/EEG-HealthLLM"
QA_DIR="${EEG_QA_DIR:-${REPO_ROOT}/EEG-HealthBench/qa}"
WEIGHTS="${HERE}/EEG-HealthLLM"
ROUTES="${MODEL_ROOT}/configs/unified_routes_5tasks.json"
EVAL_PY="${MODEL_ROOT}/code/eval/eval_eeg_qa_classification.py"

PHI="${PHI:?Set PHI to the local microsoft/Phi-3-mini-4k-instruct directory}"
EEG_DATA_ROOT="${EEG_DATA_ROOT:?Set EEG_DATA_ROOT to the processed EEG root}"
TASK="${1:-seed}"

case "${TASK}" in
  epilepsy|mumtaz|gad7|phq9|seed) JSON="${QA_DIR}/test_${TASK}_eeg_qa.json" ;;
  *) echo "Task must be one of: epilepsy, mumtaz, gad7, phq9, seed" >&2; exit 1 ;;
esac

[[ -f "${WEIGHTS}/adapter_model.bin" ]] || { echo "Missing weights: ${WEIGHTS}/adapter_model.bin" >&2; exit 1; }
[[ -d "${PHI}" ]] || { echo "Phi-3 directory not found: ${PHI}" >&2; exit 1; }
[[ -f "${JSON}" ]] || { echo "QA file not found: ${JSON}" >&2; exit 1; }
[[ -f "${ROUTES}" ]] || { echo "Route config not found: ${ROUTES}" >&2; exit 1; }

export EEG_DATA_ROOT
export PYTHONPATH="${MODEL_ROOT}/train_entry:${MODEL_ROOT}/code/train:${MODEL_ROOT}/code:${MODEL_ROOT}/shared:${PYTHONPATH:-}"

python3 -u "${EVAL_PY}" \
  --phi_base_model_path "${PHI}" \
  --model_path "${WEIGHTS}" \
  --unified_eeg_lora \
  --eeg_routes_config "${ROUTES}" \
  --eeg_route "${TASK}" \
  --test_json "${JSON}" \
  --dtype bf16 \
  --max_new_tokens 32 \
  --output_dir "${HERE}/eval_out/${TASK}"
