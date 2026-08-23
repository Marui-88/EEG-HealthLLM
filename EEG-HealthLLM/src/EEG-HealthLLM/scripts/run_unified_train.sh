#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${HERE}/unified_env.sh"

[[ -n "${PHI}" && -d "${PHI}" ]] || { echo "[FATAL] Set PHI to the Phi-3 directory." >&2; exit 1; }
[[ -n "${EEG_DATA_ROOT}" && -d "${EEG_DATA_ROOT}" ]] || { echo "[FATAL] Set EEG_DATA_ROOT to the processed EEG root." >&2; exit 1; }
[[ -f "${TRAIN_UNIFIED}" ]] || { echo "[FATAL] Build the fixed QA files first: ${TRAIN_UNIFIED}" >&2; exit 1; }
[[ -f "${ROUTES_CONFIG}" ]] || { echo "[FATAL] Route config not found: ${ROUTES_CONFIG}" >&2; exit 1; }
[[ -f "${CODE}/train/train.py" ]] || { echo "[FATAL] Training entry not found." >&2; exit 1; }

mkdir -p "${OUT_WEIGHTS}"
export EEG_DATA_ROOT
export PYTHONPATH="${TRAIN_CODE}:${TRAIN_CODE}/llava/train:${CODE}/train:${CODE}:${SHARED_CODE}:${PYTHONPATH:-}"

echo "[train] output=${OUT_WEIGHTS} batch=${BATCH} epochs=${NUM_EPOCHS} lr=${LR}"
cd "${CODE}/train"

train_args=(
  --model_name_or_path "${PHI}"
  --version phi3_instruct
  --data_path "${TRAIN_UNIFIED}"
  --eeg_json_base_dir "${EEG_DATA_ROOT}"
  --unified_eeg_lora true
  --eeg_routes_config "${ROUTES_CONFIG}"
  --lora_enable true
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
  --lora_bias none
  --eeg_log_trainable_names true
  --eeg_debug_first_batch true
  --output_dir "${OUT_WEIGHTS}"
  --num_train_epochs "${NUM_EPOCHS}"
  --per_device_train_batch_size "${BATCH}"
  --learning_rate "${LR}"
  --warmup_ratio "${WARMUP_RATIO}"
  --lr_scheduler_type cosine
  --weight_decay 0.0
  --bf16 true
  --tf32 true
  --gradient_checkpointing true
  --logging_steps 10
  --save_strategy "${SAVE_STRATEGY}"
  --report_to none
  --model_max_length 4096
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
)

if [[ "${SAVE_STRATEGY}" == "steps" ]]; then
  train_args+=(--save_steps "${SAVE_STEPS}" --save_total_limit 8)
fi
if [[ "${TASK_BALANCE}" == "1" ]]; then
  train_args+=(--task_balance_sampler true --task_balance_batches_per_route "${TASK_BALANCE_BATCHES}")
  train_args+=(--task_balance_anchor_route "${TASK_BALANCE_ANCHOR}")
fi
if [[ -n "${TASK_BALANCE_ROUTE_WEIGHTS}" ]]; then
  train_args+=(--task_balance_route_weights "${TASK_BALANCE_ROUTE_WEIGHTS}")
fi
if [[ -n "${ROUTE_CLASS_BALANCE}" ]]; then
  train_args+=(--route_class_balance "${ROUTE_CLASS_BALANCE}")
fi

python3 -u train.py "${train_args[@]}" 2>&1 | tee "${BASE}/train.log"
