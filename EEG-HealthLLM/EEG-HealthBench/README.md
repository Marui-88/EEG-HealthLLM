# EEG-HealthBench

EEG-HealthBench is the five-task benchmark used by EEG-HealthLLM for heterogeneous EEG health assessment. It provides a common closed-set question-answering format for epileptic seizure detection, major depressive disorder assessment, anxiety-risk assessment, depressive-symptom risk assessment, and three-class emotional-state assessment.

## Package contents

| Path | Purpose |
| --- | --- |
| `benchmark_spec.json` | Task metadata, signal configurations, labels, and expected split sizes. |
| `DATA_CARD.md` | Provenance, access, preprocessing, and reuse information. |
| `preprocess/` | Dataset-specific pipelines that prepare locally obtained source data. |
| `scripts/` | QA assembly utility for the five-task benchmark. |
| `qa/` | Released QA annotations, when redistribution permissions are confirmed. |

## Protocol

Each task uses one fixed subject-independent training, validation, and test protocol. Test subjects are not used for training or validation. Any z-score normalization statistics are estimated using training data only.

The benchmark reports task-level metrics and their arithmetic mean across the five tasks, giving every task equal weight. See `benchmark_spec.json` for the expected sample counts.

## Build QA files locally

Raw EEG recordings and processed EEG arrays are not included. Obtain each source dataset under its own access terms, run the corresponding preprocessing pipeline, then run:

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash EEG-HealthBench/scripts/run_build_data.sh
```

This writes portable QA files to `EEG-HealthBench/qa/` by default. Each QA record contains the task route, question-answer pair, label, and a relative EEG path or indexed EEG reference; it does not embed raw EEG signals.

## Citation and access

Please cite the accompanying EEG-HealthLLM paper and the original source dataset publications. Do not redistribute source recordings or derived files unless their respective licences permit it.
