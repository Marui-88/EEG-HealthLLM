# EEG-HealthLLM model weights

The complete released model extension is hosted at:

**https://huggingface.co/maruisaa/EEG-HealthLLM**

Download it from the GitHub repository root:

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

The directory contains the shared language-side adapter and five task-specific EEG projectors. The frozen Phi-3 backbone is distributed separately by Microsoft.

After preparing the selected EEG split and building the QA JSON files, run:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```
