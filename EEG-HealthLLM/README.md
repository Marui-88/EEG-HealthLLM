<div align="center">

# EEG-HealthLLM

**A parameter-efficient framework for unified heterogeneous EEG health assessment**

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-orange)](https://huggingface.co/maruisaa/EEG-HealthLLM)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c.svg)](https://pytorch.org/)

</div>

## About

EEG-HealthLLM adapts a multimodal LLM (Phi-3) to five heterogeneous EEG health-assessment tasks through a single language interface. It uses **task-specific EEG adapters** for signal-side alignment and a **shared LoRA** on the language backbone, so multiple tasks share one model while keeping their own signal processing.

This repository contains the full **language-side pipeline**: benchmark preprocessing, QA data assembly, training, and evaluation. The task-specific EEG encoder is an external dependency (see [External EEG encoder](#external-eeg-encoder)).

## Architecture

<p align="center">
  <img src="assets/framework.png" alt="Overall framework of EEG-HealthLLM" width="95%">
</p>

The framework maps continuous EEG into EEG tokens through a task-specific adapter, then feeds them as conditioning tokens to the frozen Phi-3 backbone, which generates a closed-set answer for each task.

## What's Included

- **Unified multi-task training & evaluation** — one model handles five EEG tasks with a shared language-side LoRA and per-task EEG routes.
- **Task-specific EEG adapters** — configurable signal-side alignment per task (`configs/unified_routes_5tasks.json`).
- **EEG-HealthBench** — a five-task benchmark with dataset-specific preprocessing and QA assembly scripts.
- **Pinned environment** — reproducible dependency lists under `environment/`.

## Repository Structure

```text
EEG-HealthLLM/
├── src/EEG-HealthLLM/       # Model, training, and evaluation code
│   ├── code/                #   Training & evaluation entry points
│   ├── configs/             #   Five-task route configuration
│   ├── scripts/             #   Unified train/eval launch scripts
│   ├── shared/              #   Shared EEG I/O utilities & external encoder interface
│   └── train_entry/         #   LLaVA-derived training backbone (Phi-3)
├── EEG-HealthBench/         # Five-task benchmark package
│   ├── benchmark_spec.json  #   Task metadata, labels, and expected split sizes
│   ├── DATA_CARD.md         #   Provenance, access, and reuse information
│   ├── preprocess/          #   Dataset-specific preprocessing pipelines
│   ├── scripts/             #   Unified QA assembly & validation
│   └── qa/                  #   Released QA annotations (when permissions allow)
├── environment/             # Python dependency lists
├── weights/                 # Hugging Face download & evaluation helpers
├── assets/                  # Figures used in this README
└── DATA_SPLITS.md           # Human-readable benchmark split summary
```

## Installation

```bash
pip install -r "environment/requirements.txt"
```

A CUDA-capable GPU with `bfloat16` support is recommended. To also rebuild task QA data from raw recordings, install the preprocessing extras:

```bash
pip install -r "environment/requirements-preprocess.txt"
```

## Model Weights

Download the released language-side adapter and five task-specific EEG adapters:

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

Download the frozen language backbone separately:

```bash
hf download microsoft/Phi-3-mini-4k-instruct \
  --local-dir "pretrained/Phi-3-mini-4k-instruct"
```

### External EEG encoder

The task-specific EEG encoder implementation is **not included** in this release. The released checkpoints contain parameters only. Training and evaluation require a compatible external implementation at `shared/model/EEGEncoder.py` that exports an `EEGEncoder` class (see [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md)).

## Data Preparation

Raw EEG recordings are **not redistributed**. Obtain each dataset from its official source, then run the corresponding preprocessing pipeline under `EEG-HealthBench/preprocess/`:

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "EEG-HealthBench/scripts/run_build_data.sh"
```

This writes portable QA files to `EEG-HealthBench/qa/` by default.

## Usage

### Training

Unified five-task training:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_train.sh"
```

<p align="center">
  <img src="assets/training_protocol.png" alt="Training protocol for single-task and unified shared language-side adaptation" width="80%">
</p>

<p align="center"><em>Training protocol: single-task vs. unified shared language-side adaptation.</em></p>

### Evaluation

Evaluate a single task with the released weights:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```

Or run the full five-task evaluation:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_eval.sh"
```

Valid task names are `epilepsy`, `mumtaz`, `gad7`, `phq9`, and `seed`. Hyperparameters and paths are configurable via `src/EEG-HealthLLM/scripts/unified_env.sh`.

## Benchmark

EEG-HealthBench unifies five EEG health-assessment tasks under a single closed-set QA format:

<p align="center">
  <img src="assets/benchmark_qa.png" alt="Closed-set generative QA formulation for the five tasks" width="85%">
</p>

| Task | Dataset | Assessment Objective | Channels | Rate (Hz) | Answer Space | Train / Val / Test |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Epilepsy | CHB-MIT | Epileptic seizure detection | 21 | 256 | no / yes | 1,782 / 442 / 496 |
| Mumtaz | Mumtaz2017 | Major depressive disorder | 19 | 200 | no / yes | 4,265 / 1,427 / 1,391 |
| GAD-7 | Young-adult EEG | Anxiety-risk assessment | 19 | 200 | no / yes | 1,380 / 420 / 480 |
| PHQ-9 | Young-adult EEG | Depressive-symptom risk | 19 | 200 | no / yes | 1,140 / 360 / 360 |
| SEED | SEED | Emotional-state assessment | 62 | 200 | negative / neutral / positive | 36,153 / 12,051 / 12,051 |

Each task uses a fixed subject-independent split (test subjects are never used for training or validation), and normalization statistics are estimated from training data only. See [`DATA_SPLITS.md`](DATA_SPLITS.md) and [`EEG-HealthBench/README.md`](EEG-HealthBench/README.md).

## Results

<p align="center">
  <img src="assets/main_results.png" alt="Task-level BAC comparison on EEG-HealthBench" width="90%">
</p>

On EEG-HealthBench, the unified framework reaches **69.58%** average balanced accuracy, outperforming independent single-task LoRA adaptation (+1.88% BAC) while reducing the language-side adapter footprint by 80%.

## License

Released for research and reproducibility. Not a medical device — do not use as a substitute for clinical diagnosis or professional medical judgment.

## Citation

```bibtex
@article{eeghealthllm,
  title  = {EEG-HealthLLM: Hierarchical Adaptation of Large Language Models
            for Unified Heterogeneous EEG Health Assessment},
  author = {Ruidong Ma and Jisheng Dang and Ronghao Lin and Bimei Wang and
            Jingwen Zhao and Wenjun Ma and Wei-Shi Zheng and Meng Wang and
            Qi Tian and Tat-Seng Chua},
  note   = {Full metadata pending publication},
}
```

---

<div align="center">

# EEG-HealthLLM

**面向异构 EEG 健康评估的统一、参数高效框架**

</div>

## 项目简介

EEG-HealthLLM 通过统一语言接口，将多模态大模型（Phi-3）适配到五个异构 EEG 健康评估任务上。它使用**任务专属 EEG 适配器**完成信号侧对齐，并在语言骨干上注入**共享 LoRA**，使多个任务共享同一模型、同时保留各自的信号处理。

本仓库包含完整的**语言侧流水线**：基准预处理、QA 数据组装、训练与评估。任务专属的 EEG 编码器为外部依赖（见 [外部 EEG 编码器](#外部-eeg-编码器)）。

## 架构

<p align="center">
  <img src="assets/framework.png" alt="EEG-HealthLLM 整体框架" width="95%">
</p>

框架将连续 EEG 经任务专属适配器映射为 EEG token，作为冻结 Phi-3 骨干的条件 token，为每个任务生成闭集答案。

## 包含内容

- **统一多任务训练与评估** —— 单模型处理五个 EEG 任务，共享语言侧 LoRA，各任务独立 EEG 路由。
- **任务专属 EEG 适配器** —— 每个任务的信号侧对齐可配置（`configs/unified_routes_5tasks.json`）。
- **EEG-HealthBench** —— 五任务基准，含各数据集的预处理与 QA 组装脚本。
- **固定依赖环境** —— `environment/` 下提供可复现的依赖清单。

## 仓库结构

```text
EEG-HealthLLM/
├── src/EEG-HealthLLM/       # 模型、训练与评估代码
│   ├── code/                #   训练与评估入口
│   ├── configs/             #   五任务路由配置
│   ├── scripts/             #   统一训练/评估启动脚本
│   ├── shared/              #   共享 EEG I/O 工具与外部编码器接口
│   └── train_entry/         #   基于 LLaVA 的训练骨干（Phi-3）
├── EEG-HealthBench/         # 五任务基准包
│   ├── benchmark_spec.json  #   任务元数据、标签与期望划分规模
│   ├── DATA_CARD.md         #   数据来源、获取与复用说明
│   ├── preprocess/          #   数据集专属预处理流水线
│   ├── scripts/             #   统一 QA 组装与校验
│   └── qa/                  #   已公开的 QA 标注（权限允许时）
├── environment/             # Python 依赖清单
├── weights/                 # Hugging Face 下载与评估辅助
├── assets/                  # 本 README 使用的图片
└── DATA_SPLITS.md           # 易读的基准划分摘要
```

## 安装

```bash
pip install -r "environment/requirements.txt"
```

建议使用支持 `bfloat16` 的 CUDA GPU。如需从原始记录重建任务 QA 数据，额外安装预处理依赖：

```bash
pip install -r "environment/requirements-preprocess.txt"
```

## 模型权重

下载公开的语言侧适配器与五个任务专属 EEG 适配器：

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

冻结的语言骨干需单独下载：

```bash
hf download microsoft/Phi-3-mini-4k-instruct \
  --local-dir "pretrained/Phi-3-mini-4k-instruct"
```

### 外部 EEG 编码器

本发布**不包含**任务专属 EEG 编码器的实现，公开的 checkpoint 仅含参数。训练与评估需要一个兼容的外部实现，位于 `shared/model/EEGEncoder.py`，导出 `EEGEncoder` 类（见 [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md)）。

## 数据准备

原始 EEG 记录**不随仓库分发**。请从各数据集官方渠道获取，然后运行 `EEG-HealthBench/preprocess/` 下对应的预处理流水线：

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "EEG-HealthBench/scripts/run_build_data.sh"
```

生成的 QA 文件默认写入 `EEG-HealthBench/qa/`。

## 使用说明

### 训练

统一五任务训练：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_train.sh"
```

<p align="center">
  <img src="assets/training_protocol.png" alt="单任务与统一共享语言侧适配的训练协议" width="80%">
</p>

<p align="center"><em>训练协议：单任务 vs. 统一共享语言侧适配。</em></p>

### 评估

使用公开权重评估单个任务：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```

或运行完整五任务评估：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_eval.sh"
```

任务名可选 `epilepsy`、`mumtaz`、`gad7`、`phq9`、`seed`。超参数与路径可通过 `src/EEG-HealthLLM/scripts/unified_env.sh` 配置。

## 基准

EEG-HealthBench 将五个 EEG 健康评估任务统一到单一的闭集问答格式下：

<p align="center">
  <img src="assets/benchmark_qa.png" alt="五任务的闭集生成式问答形式" width="85%">
</p>

| 任务 | 数据集 | 评估目标 | 通道数 | 采样率 (Hz) | 答案空间 | 训练 / 验证 / 测试 |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Epilepsy | CHB-MIT | 癫痫发作检测 | 21 | 256 | no / yes | 1,782 / 442 / 496 |
| Mumtaz | Mumtaz2017 | 重度抑郁障碍 | 19 | 200 | no / yes | 4,265 / 1,427 / 1,391 |
| GAD-7 | 青年成人 EEG | 焦虑风险评估 | 19 | 200 | no / yes | 1,380 / 420 / 480 |
| PHQ-9 | 青年成人 EEG | 抑郁症状风险 | 19 | 200 | no / yes | 1,140 / 360 / 360 |
| SEED | SEED | 情绪状态评估 | 62 | 200 | negative / neutral / positive | 36,153 / 12,051 / 12,051 |

每个任务使用固定的受试者独立划分（测试受试者不参与训练与验证），归一化统计量仅由训练数据估计。详见 [`DATA_SPLITS.md`](DATA_SPLITS.md) 与 [`EEG-HealthBench/README.md`](EEG-HealthBench/README.md)。

## 结果

<p align="center">
  <img src="assets/main_results.png" alt="EEG-HealthBench 上的任务级 BAC 对比" width="90%">
</p>

在 EEG-HealthBench 上，统一框架取得 **69.58%** 的平均平衡准确率，优于独立的单任务 LoRA 适配（+1.88% BAC），语言侧适配器占用减少 80%。

## 许可

仅用于研究与可复现性。本项目不是医疗设备，请勿作为临床诊断或专业医学判断的替代品。

## 引用

```bibtex
@article{eeghealthllm,
  title  = {EEG-HealthLLM: Hierarchical Adaptation of Large Language Models
            for Unified Heterogeneous EEG Health Assessment},
  author = {Ruidong Ma and Jisheng Dang and Ronghao Lin and Bimei Wang and
            Jingwen Zhao and Wenjun Ma and Wei-Shi Zheng and Meng Wang and
            Qi Tian and Tat-Seng Chua},
  note   = {Full metadata pending publication},
}
```
