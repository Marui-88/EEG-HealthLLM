# EEG-HealthLLM code

- `train/train.py` implements unified task-balanced language-side LoRA training.
- `train/patch_llava_arch.py` installs the EEG routing implementation into the training package.
- `eval/eval_eeg_qa_classification.py` evaluates parseable closed-set EEG answers and reports classification metrics.
- `llava/model/llava_arch.py` implements the task-specific EEG encoder/projector routes.

The route configuration is stored in `../configs/unified_routes_5tasks.json`.
