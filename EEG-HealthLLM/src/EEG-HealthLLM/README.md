# EEG-HealthLLM implementation

This directory contains the main EEG-HealthLLM implementation only.

| Path | Purpose |
| --- | --- |
| `code/train/train.py` | Unified five-task training entry |
| `code/eval/eval_eeg_qa_classification.py` | Closed-set task evaluation |
| `configs/unified_routes_5tasks.json` | Portable mapping from each task to its EEG encoder, projector, and manifest |
| `shared/` | EEG loading utilities and the external encoder interface |
| `train_entry/` | Language-model and PEFT training modules |
| `scripts/` | Portable training and evaluation launchers |

Each task route uses the released predefined subject-independent train/validation/test split. Comparison-baseline reproduction code is intentionally not included in this release.

The task-specific EEG encoder implementation is not included. Training and evaluation require a compatible external implementation as described in `shared/model/README.md`; the released encoder checkpoints contain parameters only.
