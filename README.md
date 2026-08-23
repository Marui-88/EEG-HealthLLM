# EEG-HealthLLM

Public release of the EEG-HealthLLM language-side pipeline, data preprocessing, and evaluation utilities for five heterogeneous EEG health assessment tasks. The task-specific EEG encoder implementation is not included.

## Repository layout

| Path | Description |
| --- | --- |
| `src/EEG-HealthLLM/` | EEG-HealthLLM model, training, and evaluation code |
| `EEG-HealthBench/` | Five-task benchmark package: preprocessing, QA assembly, metadata, and data documentation |
| `src/results/EEG-HealthLLM/` | Main-method test summary reported in the paper |
| `environment/` | Python dependency lists for the main method |
| `weights/` | Hugging Face download and evaluation helpers |
| `DATA_SPLITS.md` | Human-readable benchmark split summary |

This public repository contains the EEG-HealthLLM method only. It does not include code for reproducing the comparison baselines.

## Main-experiment data splits

The released experiment uses one predefined subject-independent train/validation/test split per task. Metrics are not averages over repeated cross-validation runs.

| Task | Dataset | Protocol |
| --- | --- | --- |
| Epilepsy | CHB-MIT | Predefined subject-independent split |
| Mumtaz | Mumtaz2017 | Predefined subject-independent split |
| GAD-7 | Young-adult EEG (GAD-7) | Predefined subject-independent split |
| PHQ-9 | Young-adult EEG (PHQ-9) | Predefined subject-independent split |
| SEED | SEED | Predefined subject-independent split |

See [`EEG-HealthBench/README.md`](EEG-HealthBench/README.md) and [`DATA_SPLITS.md`](DATA_SPLITS.md) for the benchmark protocol and sample counts.

## Model weights

The released language adapter and five task-specific EEG adapters are hosted at [maruisaa/EEG-HealthLLM](https://huggingface.co/maruisaa/EEG-HealthLLM). From the repository root, download them to the expected directory:

The encoder checkpoint files contain parameters only. Training and evaluation additionally require a compatible external encoder implementation following [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md).

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

Download the frozen language backbone separately:

```bash
hf download microsoft/Phi-3-mini-4k-instruct \
  --local-dir "pretrained/Phi-3-mini-4k-instruct"
```

## Environment

```bash
pip install -r "environment/requirements.txt"
```

A CUDA-capable GPU with bfloat16 support is recommended.

## Data preparation

Raw EEG recordings are not redistributed. Obtain each dataset from its official source and use the corresponding preprocessing pipeline under `EEG-HealthBench/preprocess/`.

Each preprocessing entry point writes the released split directly to this layout:

```text
EEG_DATA_ROOT/
|-- epilepsy/{train,val,test}_eeg_qa.json
|-- mumtaz/{train,val,test}_eeg_qa.json
|-- gad7/{train,val,test}_eeg_qa.json
|-- phq9/{train,val,test}_eeg_qa.json
`-- seed/{train,val,test}_eeg_qa.json
```

Build the unified training file and the five test files:

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "EEG-HealthBench/scripts/run_build_data.sh"
```

The resulting QA files are written to `EEG-HealthBench/qa/` by default. They are not included in this source release until the permissions for distributing the derived annotations have been confirmed.

## Quick evaluation

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```

Valid task names are `epilepsy`, `mumtaz`, `gad7`, `phq9`, and `seed`.

## Intended use

EEG-HealthLLM is released for research and reproducibility. It is not a medical device and must not be used as a substitute for clinical diagnosis or professional medical judgment.

## Citation

Please cite the accompanying EEG-HealthLLM paper. Full bibliographic metadata will be added after publication.
