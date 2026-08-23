# Environment setup

This directory separates dependencies needed for model training and evaluation from the optional dependencies needed to preprocess raw EEG recordings.

## Training and evaluation

From the repository root:

```bash
pip install -r environment/requirements.txt
```

## Raw-data preprocessing

Install this only when rebuilding task QA files from the original EEG datasets:

```bash
pip install -r environment/requirements-preprocess.txt
```

`requirements-preprocess.txt` includes all training and evaluation dependencies.

A CUDA-capable GPU with bfloat16 support is recommended for training and evaluation.
