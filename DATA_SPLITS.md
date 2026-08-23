# EEG-HealthLLM Data Split Protocol

## Main-experiment splits

Each task uses one predefined subject-independent training, validation, and test split. The reported results are therefore not cross-validation averages.

| Task | Dataset | Protocol | Train / Validation / Test samples |
| --- | --- | --- | ---: |
| Epilepsy | CHB-MIT | Predefined subject-independent split | 1782 / 442 / 496 |
| Mumtaz | Mumtaz2017 | Predefined subject-independent split | 4265 / 1427 / 1391 |
| GAD-7 | Young-adult EEG (GAD-7) | Predefined subject-independent split | 1380 / 420 / 480 |
| PHQ-9 | Young-adult EEG (PHQ-9) | Predefined subject-independent split | 1140 / 360 / 360 |
| SEED | SEED | Predefined subject-independent split | 36153 / 12051 / 12051 |

`EEG-HealthBench/scripts/build_unified_5tasks.py` validates these five task-level sample counts when it builds the unified training and test QA files.

The five-task summary metric is the arithmetic mean of the task-level metrics, giving each task equal weight.

## Data availability

Raw EEG recordings are not redistributed. Obtain each dataset from its official source and use the preprocessing utilities under `EEG-HealthBench/preprocess/` when preparing a local benchmark layout.
