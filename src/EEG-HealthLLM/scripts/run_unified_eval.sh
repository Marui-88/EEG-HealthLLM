#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HERE}/unified_env.sh"

WEIGHTS="${1:-${WEIGHTS_ROOT}}"
[[ -n "${PHI}" && -d "${PHI}" ]] || { echo "[FATAL] Set PHI to the Phi-3 directory." >&2; exit 1; }
[[ -n "${EEG_DATA_ROOT}" && -d "${EEG_DATA_ROOT}" ]] || { echo "[FATAL] Set EEG_DATA_ROOT to the processed EEG root." >&2; exit 1; }
[[ -f "${WEIGHTS}/adapter_model.bin" ]] || { echo "[FATAL] Released adapter not found: ${WEIGHTS}" >&2; exit 1; }
[[ -f "${ROUTES_CONFIG}" ]] || { echo "[FATAL] Route config not found: ${ROUTES_CONFIG}" >&2; exit 1; }

for test_json in "${TEST_EPILEPSY}" "${TEST_MUMTAZ}" "${TEST_GAD7}" "${TEST_PHQ9}" "${TEST_SEED}"; do
  [[ -f "${test_json}" ]] || { echo "[FATAL] QA file not found: ${test_json}" >&2; exit 1; }
done

mkdir -p "${EVAL_EPILEPSY_DIR}" "${EVAL_MUMTAZ_DIR}" "${EVAL_GAD7_DIR}" "${EVAL_PHQ9_DIR}" "${EVAL_SEED_DIR}"
export EEG_DATA_ROOT
export PYTHONPATH="${TRAIN_CODE}:${TRAIN_CODE}/llava/train:${CODE}/train:${CODE}:${SHARED_CODE}:${PYTHONPATH:-}"

EVAL_PY="${CODE}/eval/eval_eeg_qa_classification.py"
common=(
  --model_path "${WEIGHTS}"
  --phi_base_model_path "${PHI}"
  --unified_eeg_lora
  --eeg_routes_config "${ROUTES_CONFIG}"
  --dtype bf16
  --max_new_tokens 32
  --eval_batch_size "${EVAL_BATCH}"
  --progress_every "${EVAL_PROGRESS_EVERY}"
)

python3 -u "${EVAL_PY}" "${common[@]}" --test_json "${TEST_EPILEPSY}" --eeg_route epilepsy --output_dir "${EVAL_EPILEPSY_DIR}"
python3 -u "${EVAL_PY}" "${common[@]}" --test_json "${TEST_MUMTAZ}" --eeg_route mumtaz --output_dir "${EVAL_MUMTAZ_DIR}"
python3 -u "${EVAL_PY}" "${common[@]}" --test_json "${TEST_GAD7}" --eeg_route gad7 --output_dir "${EVAL_GAD7_DIR}"
python3 -u "${EVAL_PY}" "${common[@]}" --test_json "${TEST_PHQ9}" --eeg_route phq9 --output_dir "${EVAL_PHQ9_DIR}"
python3 -u "${EVAL_PY}" "${common[@]}" --test_json "${TEST_SEED}" --eeg_route seed --output_dir "${EVAL_SEED_DIR}"
