<div align="center">

# EEG-HealthLLM

**Hierarchical Adaptation of Large Language Models for Unified Heterogeneous EEG Health Assessment**

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-orange)](https://huggingface.co/maruisaa/EEG-HealthLLM)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c.svg)](https://pytorch.org/)

</div>

## Abstract

Electroencephalography (EEG) provides a non-invasive means for neurological and mental health assessment, yet existing EEG models are typically developed for individual tasks and are difficult to unify across heterogeneous signal configurations and assessment objectives. Large language models (LLMs) offer a common interface for multiple tasks, but adapting heterogeneous EEG signals to a shared LLM raises a key challenge: how to preserve task-specific signal characteristics while enabling effective language-side parameter sharing.

To address this problem, we propose **EEG-HealthLLM**, a unified and parameter-efficient framework for heterogeneous EEG health assessment. We introduce an **Asymmetric Hierarchical Adaptation Strategy**: task-specific EEG adapters preserve heterogeneous spatio-temporal dynamics, while a unified shared LoRA is injected into the LLM backbone (e.g., Phi-3) to capture shared high-level assessment semantics across tasks. We further establish **EEG-HealthBench**, which reorganizes five existing EEG resources into paradigms covering epileptic seizure detection, major depressive disorder assessment, anxiety-risk assessment, depressive-symptom risk assessment, and emotional-state assessment under a unified subject-independent protocol.

> **Highlights**
>
> - **69.58%** average balanced accuracy (BAC) on EEG-HealthBench, ranking **first** among the evaluated methods in both average BAC and macro-F1.
> - **+1.88% BAC** (67.70% → 69.58%) over independent single-task LoRA adaptation, while reducing the aggregate language-side adapter footprint by **80.0%**.
> - A unified **closed-set generative QA** interface that organizes five heterogeneous EEG tasks under one language interface.

---

## Table of Contents

- [Overview](#-overview)
- [Key Contributions](#-key-contributions)
- [Method](#-method)
- [EEG-HealthBench](#-eeg-healthbench)
- [Main Results](#-main-results)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Quick Start](#-quick-start)
- [Citation](#-citation)
- [License & Intended Use](#-license--intended-use)
- [中文文档](#中文文档)

---

## 📖 Overview

EEG-HealthLLM adapts a multimodal LLM architecture to heterogeneous EEG signals through task-specific EEG pathways while retaining a shared Phi-3 language backbone and a generative output interface. The framework maps continuous EEG into EEG tokens via task-specific adapters and organizes multiple health-assessment tasks as closed-set generative QA.

<p align="center">
  <img src="assets/framework.png" alt="Overall framework of EEG-HealthLLM" width="95%">
</p>

<p align="center"><em><b>Figure 1.</b> Overall framework of EEG-HealthLLM. (a) Overall architecture; (b) task-specific EEG adapter for continuous EEG token generation; (c) hierarchical sharing strategy with task-specific signal-side adaptation and shared language-side LoRA. The medical-image pathway is shown for architectural context, while experiments focus on EEG.</em></p>

The central design question is **where to specialize and where to share**. Low-level EEG alignment must remain task-specific to preserve signal structure and statistics, whereas high-level language-side adaptation can be shared once heterogeneous EEG representations are mapped into a common language embedding space.

## ✨ Key Contributions

- **A unified, parameter-efficient framework** — EEG-HealthLLM maps heterogeneous EEG signals into continuous EEG tokens through task-specific adapters and organizes multiple tasks as closed-set generative QA under a Phi-3 backbone.
- **A hierarchical modeling strategy** — combining low-level *task-specific* EEG alignment with high-level *shared* language-side LoRA adaptation, preserving task-specific EEG structure while enabling cross-task sharing and reducing redundant adapter storage.
- **EEG-HealthBench** — a five-paradigm benchmark constructed from five existing EEG resources (CHB-MIT, Mumtaz2017, young-adult EEG GAD-7/PHQ-9, SEED) under a unified subject-independent protocol and closed-set generative QA format.

## 🔧 Method

<p align="center">
  <img src="assets/training_protocol.png" alt="Training protocol for single-task and unified shared language-side adaptation" width="80%">
</p>

<p align="center"><em><b>Figure 3.</b> Training protocol for single-task and unified shared language-side adaptation.</em></p>

Given the set of tasks $\mathcal{R} = \{1, \dots, 5\}$, each task $r$ is associated with a predefined answer set $\mathcal{A}_r$ and a task-specific question. EEG inputs are first mapped into continuous EEG tokens via task-specific EEG adapters, which serve as conditioning tokens for the frozen Phi-3 backbone. The backbone then autoregressively generates the target answer under a conditional cross-entropy objective.

This release contains the **language-side pipeline only** (adapter training/evaluation and the shared LoRA). The task-specific EEG encoder implementation is external; the released checkpoints contain parameters only — see [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md).

## 🏥 EEG-HealthBench

EEG-HealthBench is the five-task benchmark used by EEG-HealthLLM, providing a common **closed-set generative QA** format across five heterogeneous EEG health-assessment tasks.

<p align="center">
  <img src="assets/benchmark_qa.png" alt="Closed-set generative QA formulation for the five tasks" width="85%">
</p>

<p align="center"><em><b>Figure 2.</b> Closed-set generative QA formulation for the five EEG health assessment tasks. (a) Unified answer spaces across the five tasks; (b) task-specific questions under a shared closed-set generative interface.</em></p>

| Task | Dataset | Assessment Objective | Channels | Rate (Hz) | Answer Space | Train / Val / Test |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Epilepsy | CHB-MIT | Epileptic seizure detection | 21 | 256 | no / yes | 1,782 / 442 / 496 |
| Mumtaz | Mumtaz2017 | Major depressive disorder | 19 | 200 | no / yes | 4,265 / 1,427 / 1,391 |
| GAD-7 | Young-adult EEG | Anxiety-risk assessment | 19 | 200 | no / yes | 1,380 / 420 / 480 |
| PHQ-9 | Young-adult EEG | Depressive-symptom risk | 19 | 200 | no / yes | 1,140 / 360 / 360 |
| SEED | SEED | Emotional-state assessment | 62 | 200 | negative / neutral / positive | 36,153 / 12,051 / 12,051 |

Each task uses one fixed **subject-independent** train/validation/test split (test subjects are never used for training or validation), and any normalization statistics are estimated from training data only. The five-task summary metric is the arithmetic mean of task-level metrics, giving every task equal weight. See [`DATA_SPLITS.md`](DATA_SPLITS.md) and [`EEG-HealthBench/README.md`](EEG-HealthBench/README.md) for details.

## 📊 Main Results

<p align="center">
  <img src="assets/main_results.png" alt="Task-level BAC comparison of representative methods on EEG-HealthBench" width="90%">
</p>

<p align="center"><em><b>Figure 4.</b> Task-level BAC comparison of representative methods on EEG-HealthBench.</em></p>

EEG-HealthLLM achieves **69.58%** average BAC on EEG-HealthBench, ranking first among evaluated methods in both average BAC and macro-F1. Compared with independent single-task LoRA adaptation, it improves average BAC by **+1.88%** while reducing the aggregate language-side adapter footprint by **80.0%**. Further analyses (reported in the paper) reveal task-dependent cross-task interactions and trade-offs that support the proposed hierarchical adaptation strategy.

## 📁 Repository Structure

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

> This public repository contains the **EEG-HealthLLM method only**. Code for reproducing the comparison baselines is not included.

## 🚀 Getting Started

### 1. Environment

```bash
pip install -r "environment/requirements.txt"
```

A CUDA-capable GPU with `bfloat16` support is recommended. To also rebuild task QA data from raw recordings, install the preprocessing extras:

```bash
pip install -r "environment/requirements-preprocess.txt"
```

### 2. Model Weights

The released language-side adapter and five task-specific EEG adapters are hosted on Hugging Face:

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

Download the frozen language backbone separately:

```bash
hf download microsoft/Phi-3-mini-4k-instruct \
  --local-dir "pretrained/Phi-3-mini-4k-instruct"
```

> The released checkpoints contain **parameters only**. Training and evaluation additionally require a compatible external EEG encoder implementation following [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md).

### 3. Data Preparation

Raw EEG recordings are **not redistributed**. Obtain each dataset from its official source, then run the corresponding preprocessing pipeline under `EEG-HealthBench/preprocess/`. Build the unified training file and five test files with:

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "EEG-HealthBench/scripts/run_build_data.sh"
```

This writes portable QA files to `EEG-HealthBench/qa/` by default.

## 🏃 Quick Start

**Evaluate a single task** with the released weights:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```

Valid task names are `epilepsy`, `mumtaz`, `gad7`, `phq9`, and `seed`.

**Unified five-task training**:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_train.sh"
```

**Unified five-task evaluation**:

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_eval.sh"
```

Hyperparameters and paths are configurable via `src/EEG-HealthLLM/scripts/unified_env.sh`.

## 📝 Citation

If you find this work useful, please cite the accompanying EEG-HealthLLM paper. Full bibliographic metadata will be added after publication.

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

## 📄 License & Intended Use

EEG-HealthLLM is released for **research and reproducibility**. It is not a medical device and must not be used as a substitute for clinical diagnosis or professional medical judgment.

---

<div align="center">

# 中文文档

</div>

## 摘要

脑电图（EEG）为神经与心理健康评估提供了一种非侵入式手段，但现有 EEG 模型通常针对单一任务开发，难以在异构的信号配置与评估目标之间统一。大语言模型（LLM）为多任务提供了统一接口，但将异构 EEG 信号适配到共享 LLM 上，带来一个关键挑战：如何在保留任务特异性信号特征的同时，实现有效的语言侧参数共享。

为此，我们提出 **EEG-HealthLLM**，一个面向异构 EEG 健康评估的统一、参数高效框架。我们引入**非对称层级适配策略（Asymmetric Hierarchical Adaptation Strategy）**：任务专属的 EEG 适配器保留异构时空动态，同时在 LLM 骨干（如 Phi-3）中注入统一的共享 LoRA，以捕捉跨任务的高层评估语义。我们进一步构建了 **EEG-HealthBench**，将五个现有 EEG 资源重组为统一的受试者独立协议下的五类范式，覆盖癫痫发作检测、重度抑郁障碍评估、焦虑风险评估、抑郁症状风险评估与情绪状态评估。

> **核心亮点**
>
> - 在 EEG-HealthBench 上取得 **69.58%** 的平均平衡准确率（BAC），在平均 BAC 与 macro-F1 两项指标上均**位列第一**。
> - 相比独立的单任务 LoRA 适配，平均 BAC 提升 **+1.88%**（67.70% → 69.58%），同时语言侧适配器总占用**减少 80.0%**。
> - 通过统一的**闭集生成式问答（closed-set generative QA）**接口，将五个异构 EEG 任务组织到同一语言接口之下。

## 目录

- [概述](#-概述)
- [主要贡献](#-主要贡献)
- [方法](#-方法)
- [EEG-HealthBench](#-eeg-healthbench-1)
- [主要结果](#-主要结果)
- [仓库结构](#-仓库结构)
- [快速开始](#-快速开始)
- [使用示例](#-使用示例)
- [引用](#-引用)
- [许可与使用说明](#-许可与使用说明)

## 📖 概述

EEG-HealthLLM 通过任务专属的 EEG 通路，将多模态 LLM 架构适配到异构 EEG 信号上，同时保留共享的 Phi-3 语言骨干与生成式输出接口。框架通过任务专属适配器将连续 EEG 映射为 EEG token，并将多个健康评估任务组织为闭集生成式问答。

<p align="center">
  <img src="assets/framework.png" alt="EEG-HealthLLM 整体框架" width="95%">
</p>

<p align="center"><em><b>图 1.</b> EEG-HealthLLM 整体框架。（a）整体架构；（b）用于连续 EEG token 生成的任务专属 EEG 适配器；（c）任务专属信号侧适配与共享语言侧 LoRA 的层级共享策略。医学图像通路仅用于架构对照，实验聚焦于 EEG。</em></p>

设计的核心问题在于**何处特化、何处共享**：底层 EEG 对齐必须保持任务专属，以保留信号结构与统计特性；而当异构 EEG 表示被映射到统一的语言嵌入空间后，高层的语言侧适配则可以共享。

## ✨ 主要贡献

- **统一且参数高效的框架** —— EEG-HealthLLM 通过任务专属适配器将异构 EEG 信号映射为连续 EEG token，并在 Phi-3 骨干下将多个任务组织为闭集生成式问答。
- **层级建模策略** —— 将底层*任务专属*的 EEG 对齐与高层*共享*的语言侧 LoRA 适配相结合，在保留任务专属 EEG 结构的同时实现跨任务共享，并降低冗余适配器存储。
- **EEG-HealthBench** —— 由五个现有 EEG 资源（CHB-MIT、Mumtaz2017、青年成人 EEG 的 GAD-7/PHQ-9、SEED）构建的五范式基准，采用统一的受试者独立协议与闭集生成式问答格式。

## 🔧 方法

<p align="center">
  <img src="assets/training_protocol.png" alt="单任务与统一共享语言侧适配的训练协议" width="80%">
</p>

<p align="center"><em><b>图 3.</b> 单任务与统一共享语言侧适配的训练协议。</em></p>

给定任务集合 $\mathcal{R} = \{1, \dots, 5\}$，每个任务 $r$ 关联一个预定义答案集 $\mathcal{A}_r$ 与一个任务专属问题。EEG 输入首先经任务专属适配器映射为连续 EEG token，作为冻结 Phi-3 骨干的条件 token；骨干随后在条件交叉熵目标下自回归地生成目标答案。

本仓库仅公开**语言侧流水线**（适配器训练/评估与共享 LoRA）。任务专属的 EEG 编码器实现为外部依赖，公开的 checkpoint 仅包含参数——详见 [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md)。

## 🏥 EEG-HealthBench

EEG-HealthBench 是 EEG-HealthLLM 使用的五任务基准，为五个异构 EEG 健康评估任务提供统一的**闭集生成式问答**格式。

<p align="center">
  <img src="assets/benchmark_qa.png" alt="五任务的闭集生成式问答形式" width="85%">
</p>

<p align="center"><em><b>图 2.</b> EEG-HealthBench 中五个 EEG 健康评估任务的闭集生成式问答形式。（a）五个任务统一的答案空间；（b）共享闭集生成式接口下的任务专属问题。</em></p>

| 任务 | 数据集 | 评估目标 | 通道数 | 采样率 (Hz) | 答案空间 | 训练 / 验证 / 测试 |
| --- | --- | --- | ---: | ---: | --- | ---: |
| Epilepsy | CHB-MIT | 癫痫发作检测 | 21 | 256 | no / yes | 1,782 / 442 / 496 |
| Mumtaz | Mumtaz2017 | 重度抑郁障碍 | 19 | 200 | no / yes | 4,265 / 1,427 / 1,391 |
| GAD-7 | 青年成人 EEG | 焦虑风险评估 | 19 | 200 | no / yes | 1,380 / 420 / 480 |
| PHQ-9 | 青年成人 EEG | 抑郁症状风险 | 19 | 200 | no / yes | 1,140 / 360 / 360 |
| SEED | SEED | 情绪状态评估 | 62 | 200 | negative / neutral / positive | 36,153 / 12,051 / 12,051 |

每个任务使用固定的**受试者独立**训练/验证/测试划分（测试受试者不参与训练与验证），且所有归一化统计量仅由训练数据估计。五任务汇总指标为各任务指标算术平均，各任务权重相等。详见 [`DATA_SPLITS.md`](DATA_SPLITS.md) 与 [`EEG-HealthBench/README.md`](EEG-HealthBench/README.md)。

## 📊 主要结果

<p align="center">
  <img src="assets/main_results.png" alt="代表性方法在 EEG-HealthBench 上的任务级 BAC 对比" width="90%">
</p>

<p align="center"><em><b>图 4.</b> 代表性方法在 EEG-HealthBench 上的任务级 BAC 对比。</em></p>

EEG-HealthLLM 在 EEG-HealthBench 上取得 **69.58%** 的平均 BAC，在平均 BAC 与 macro-F1 上均位列所评估方法第一。相比独立的单任务 LoRA 适配，平均 BAC 提升 **+1.88%**，语言侧适配器总占用减少 **80.0%**。论文中的进一步分析揭示了任务相关的跨任务交互与权衡，支撑了所提出的层级适配策略。

## 📁 仓库结构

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

> 本公开仓库仅包含 **EEG-HealthLLM 方法本身**，不包含复现对比基线所需的代码。

## 🚀 快速开始

### 1. 环境

```bash
pip install -r "environment/requirements.txt"
```

建议使用支持 `bfloat16` 的 CUDA GPU。如需从原始记录重建任务 QA 数据，额外安装预处理依赖：

```bash
pip install -r "environment/requirements-preprocess.txt"
```

### 2. 模型权重

公开的语言侧适配器与五个任务专属 EEG 适配器托管于 Hugging Face：

```bash
hf download maruisaa/EEG-HealthLLM \
  --local-dir "weights/EEG-HealthLLM"
```

冻结的语言骨干需单独下载：

```bash
hf download microsoft/Phi-3-mini-4k-instruct \
  --local-dir "pretrained/Phi-3-mini-4k-instruct"
```

> 公开的 checkpoint 仅包含**参数**。训练与评估还需一个兼容的外部 EEG 编码器实现，见 [`src/EEG-HealthLLM/shared/model/README.md`](src/EEG-HealthLLM/shared/model/README.md)。

### 3. 数据准备

原始 EEG 记录**不随仓库分发**。请从各数据集的官方渠道获取，然后运行 `EEG-HealthBench/preprocess/` 下对应的预处理流水线，并构建统一训练文件与五个测试文件：

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "EEG-HealthBench/scripts/run_build_data.sh"
```

生成的 QA 文件默认写入 `EEG-HealthBench/qa/`。

## 🏃 使用示例

**单任务评估**（使用公开权重）：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "weights/evaluate_example.sh" seed
```

任务名可选 `epilepsy`、`mumtaz`、`gad7`、`phq9`、`seed`。

**统一五任务训练**：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_train.sh"
```

**统一五任务评估**：

```bash
PHI=/path/to/Phi-3-mini-4k-instruct \
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash "src/EEG-HealthLLM/scripts/run_unified_eval.sh"
```

超参数与路径可通过 `src/EEG-HealthLLM/scripts/unified_env.sh` 配置。

## 📝 引用

如本工作对您有帮助，请引用对应的 EEG-HealthLLM 论文。完整文献元数据将在发表后补充。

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

## 📄 许可与使用说明

EEG-HealthLLM 仅用于**研究与可复现性**。它不是医疗设备，不得作为临床诊断或专业医学判断的替代品。
