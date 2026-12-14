<div align="center">

# <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA: Post-Training a Real-Time Robot-Use Agent

Official repository for **["Fast-RUA: Post-Training a Real-Time Robot-Use Agent"](https://arxiv.org/abs/2612.06021)**.

<a href="https://arxiv.org/abs/2612.06021"><img src="assets/badges/arxiv.svg" height="22" alt="arXiv: 2612.06021" /></a>
<a href="https://roboterax.github.io/Fast-RUA/"><img src="assets/badges/project-page.svg" height="22" alt="Project Page" /></a>
<a href="https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935"><img src="assets/badges/huggingface.svg" height="22" alt="Hugging Face" /></a>
<a href="https://www.modelscope.cn/collections/haodong123/Fast-RUA"><img src="assets/badges/modelscope.svg" height="22" alt="ModelScope" /></a>
<a href="https://roboterax.github.io/Fast-RUA/join/"><img src="assets/badges/wechat.svg" height="22" alt="Fast-RUA WeChat groups" /></a>

</div>

## News

- **[2026-12-13]** We updated **Fast-RUA-SFT-Action-Reasoning** with improved data quality. Available on [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) and [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning).
- **[2026-12-11]** We added a [guide for integrating new robot hardware with Fast-RUA](docs/real_robot_adaptation.md), covering single- and dual-arm setups, camera calibration, and a staged workflow for building adapters with coding agents and validating them on your own hardware.

<!--
- **[2026-12-10]** We released **Fast-RUA-SFT-Action-Reasoning**, a new simulation Action SFT dataset with concise reasoning before tool calls, on [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) and [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning).
- **[2026-12-09] [Important Notice — Please `git pull`]** We unified `examples/eval/` and `serving/` into one-command **3D `rua_harness`** evaluation scripts with **non-thinking mode** (`enable_thinking=false`) and **DFlash2 speculative decoding** (`SPEC_METHOD=dflash`) enabled by default. **If you cloned the repo before commit [`351192a`](https://github.com/roboterax/Fast-RUA/commit/351192a) (Dec 9, 2026), please run `git pull`** — earlier README evaluation commands were already valid, whereas the older standalone `examples/eval/` scripts were separate Ray/veRL cluster recipes (`enable_thinking=true`, without DFlash2) that could be confused with the 3D `rua_harness` workflow and run much slower.
- **[2026-12-09]** We released the 50:50 VQA co-training teacher dataset **Fast-RUA-SFT-VQA** (`100,722` thinking-mode VQA turns filtered to `<= 8,192` answer tokens from FineVision & LLaVA-OneVision-1.5) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA).
- **[2026-12-07]** We released the simulation Action SFT dataset **Fast-RUA-SFT-Action** (33,932 train + 255 val concise decision turns across LIBERO/LIBERO-PRO, RoboCasa, RoboTwin 2.0, and RoboDojo) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action), along with the unified episode-to-SFT exporter (`sft/scripts/export_episodes_to_sft.py`).
- **[2026-12-07]** We released **Fast-RUA-Qwen4-35B-A3B-SFT** on [Hugging Face](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and [ModelScope](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT), with a higher RoboLab success rate and less than half the median inference latency of **Fast-RUA-27B-SFT**.
- **[2026-12-05]** We open-sourced the full Fast-RUA training/inference codebase and released all 5 model checkpoints (**27B-RL**, **27B-Real**, **27B-SFT**, **9B-SFT**, **4B-SFT**) on [Hugging Face](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935) and [ModelScope](https://www.modelscope.cn/collections/haodong123/Fast-RUA).
- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2612.06021) and [project page](https://roboterax.github.io/Fast-RUA/) are now available.
-->

## Overview

> [!IMPORTANT]
> **🤖 TL;DR — Build Your Own RUA**
>
> Fast-RUA is a **fully open-source pipeline** that helps you build your own robot-use agent (RUA), **deploy it locally**, and **run it in real time!**
>
> **What this repo contains:**
>
> - **[GPT teacher trajectories](#datasets):** All GPT-generated teacher trajectories used for training.
> - **[General VQA data](#datasets):** General-purpose VQA data for co-training.
> - **[Harness](harness/):** A unified harness with code-as-action and 3D perception tools.
> - **[SFT](sft/) + [RL](rl/) code:** The complete supervised fine-tuning and online reinforcement learning codebase.
> - **[Model checkpoints](#model-checkpoints):** SFT checkpoints at multiple model sizes, plus RL and real-robot checkpoints.
>
> **Recommended Minimum Computational Resources:**
>
> - **Inference:** RTX 4090 / 5090.
> - **Post-training:**
>   - **Qwen 4B / 9B models:** 2–4 nodes A100 GPUs.
>   - **Qwen 27B models:** 2–4 nodes H100 GPUs.

**TL;DR — Method & Results:** Built on **Qwen3.8-27B**, Fast-RUA combines **3D perception**, **SFT on concise expert traces**, and **simulation RL** to enable **sub-second tool calls**, **efficient post-training**, and **zero-shot transfer** to unseen simulation tasks and long-horizon real-world tasks.

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA overview: simulation post-training, efficient robot-use decisions, and transfer to a physical robot." width="75%"></a>
</p>

See the [project page](https://roboterax.github.io/Fast-RUA/) for the method, experiments, and robot demonstrations.

## Installation

Fast-RUA separates its runtimes cleanly into modular environments (using a PEAR-style `scripts/install.sh` pinned installer under a shared `WORK_DIR`, plus standalone benchmark setup scripts under `harness/scripts/setup/`):

```bash
# 1. 3D perception & control harness (+ SAM3 service)
pip install -r harness/requirements.txt

# 2. RL training, vLLM serving & pinned simulator runtimes (brings its own uv + micromamba)
export WORK_DIR=/path/to/fast-rua-work
bash scripts/install.sh libero_run    # verl + LIBERO + GPU verification (or: verl, server, robolab, robodojo)

# 3. Optional standalone benchmark venvs for 3D rua_harness evaluation (creates harness/.venvs/bench-*)
bash harness/scripts/setup/setup_libero.sh
bash harness/scripts/setup/setup_robocasa.sh
bash harness/scripts/setup/setup_robotwin.sh
```

See [`docs/getting_started/installation.md`](docs/getting_started/installation.md) for the full target table (`verl`, `server`, `robolab`, `robodojo`, `evalscope`, `rua_harness_host`, etc.), CPU-node build instructions, SFT / DFlash2 serving requirements, and [`harness/config/env.example.sh`](harness/config/env.example.sh) environment variables.

## Quick Start

[All model checkpoints](#model-checkpoints) · [All datasets](#datasets) · [Detailed setup](docs/getting_started/quickstart.md)

### 1. LIBERO Evaluation

Download: [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) · [SAM3](https://huggingface.co/facebook/sam3) · [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). Use the local paths in the command below.

Run a LIBERO episode with local serving ([configuration and multi-node evaluation](docs/getting_started/quickstart.md#libero-evaluation)):

```bash
# One-click single-node evaluation via 3D rua_harness (add MODE=batch for full sweeps)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh
```

### 2. RoboLab-120 & Multi-Simulator Evaluation

Reuse the [Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL), [SAM3](https://huggingface.co/facebook/sam3), and [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) checkpoints from the LIBERO example.

Evaluate zero-shot transfer on **[RoboLab](https://github.com/NVlabs/RoboLab)-120** ([configuration and batch runs](docs/getting_started/quickstart.md#robolab-120-evaluation)):

```bash
# Run a single RoboLab episode
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
WORK_DIR=/path/to/fast-rua-work \
TASK=AnimalsInBinTask SEED=0 \
  bash examples/eval/eval_robolab.sh
```

For **RoboTwin 2.0**, **RoboCasa**, and **RoboDojo**, see the [benchmark guide](docs/getting_started/quickstart.md#other-simulation-benchmarks).

### 3. Real-Robot Testing (Franka FR3)

Download: [Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) · [SAM3](https://huggingface.co/facebook/sam3) · [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2).

Test Fast-RUA on **Franka FR3 + Robotiq 2F-85** ([setup and calibration](docs/real_robot.md)):

```bash
# 1) Read-only camera & safety check (default; no robot motion)
ROBOT_CONFIG=harness/config/fr3.local.json \
  bash examples/eval/eval_franka_real.sh

# 2) Run a task (press 'q' or Ctrl+C to stop)
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math \
TASK="Solve the equation on the whiteboard and write the answer." \
  bash examples/eval/eval_franka_real.sh
```

See the [deployment guide](docs/real_robot.md) for remote serving and task skills, or the [adaptation guide](docs/real_robot_adaptation.md) for other single- or dual-arm robots.

### 4. SFT Training on Teacher Trajectories (`sft/`)

Base model: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

Download [Fast-RUA-SFT-Action](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and extract its image shards into the dataset directory. For optional 50:50 VQA co-training, add [Fast-RUA-SFT-VQA](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA). See [all datasets](#datasets) for the reasoning variant and ModelScope downloads.

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # optional: enables 50:50 VQA co-training
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# Dry-run dataset & supervision boundary check (no GPU required)
bash sft/scripts/run_sft_qwen27b.sh --check-data

# Launch multi-GPU DeepSpeed ZeRO-2 SFT (Qwen3.8-27B)
bash sft/scripts/run_sft_qwen27b.sh

# Optional: Qwen3.5-4B (2x8 GPUs) or Qwen3.5-9B (4x8 GPUs)
bash sft/scripts/run_sft_qwen35.sh 4B   # or: 9B
```

See [`sft/README.md`](sft/README.md) for dataset formatting, VQA teacher preparation, and 4B/9B/27B training details.

### 5. Online RL Training on LIBERO (`rl/`)

Start from your SFT checkpoint or [Fast-RUA-27B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT). Launch [SAM3](https://huggingface.co/facebook/sam3) and run online GRPO RL across all four [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) suites:

```bash
pip install -r harness/requirements.txt
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

export MODEL=/path/to/fast-rua-sft-checkpoint
export WORK_DIR=/path/to/fast-rua-work
export RUA_HARNESS_BENCH=libero   # or libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

See [`rl/README.md`](rl/README.md) for multi-node rollout setup (`rl/scripts/start_rollout_node.sh`).

## Model Checkpoints

All Fast-RUA checkpoints are released in standard Hugging Face `safetensors` format (with `config.json` and tokenizer/processor files) on both **Hugging Face** ([Fast-RUA Collection](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)) and **ModelScope** ([Fast-RUA Collection](https://www.modelscope.cn/collections/haodong123/Fast-RUA)):

| Model | Backbone | Training Stage | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-27B-RL** *(Recommended — Sim)* | Qwen3.8-27B | SFT + Online GRPO RL (LIBERO, 44 updates) | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) |
| **Fast-RUA-27B-Real** *(Recommended — Real FR3)* | Qwen3.8-27B | SFT + Custom Simulation Environments (for real FR3) | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real) |
| **Fast-RUA-27B-SFT** | Qwen3.8-27B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-SFT) |
| **Fast-RUA-Qwen4-35B-A3B-SFT** | Qwen4-35B-A3B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | [Download](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) |
| **Fast-RUA-9B-SFT** | Qwen3.5-9B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-9B-SFT) |
| **Fast-RUA-4B-SFT** | Qwen3.5-4B | Concise SFT + 50:50 VQA Co-Training | [Download](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | [Download](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) |

- **3D Perception Backbone**: [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3)
- **DFlash2 Draft Model**: [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)

```bash
# Download from Hugging Face
huggingface-cli download Haodong082399/Fast-RUA-27B-RL --local-dir ./checkpoints/Fast-RUA-27B-RL
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2

# Or download Fast-RUA checkpoints from ModelScope
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir ./checkpoints/Fast-RUA-27B-RL
```

## Datasets

| Dataset | Description | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- |
| **Fast-RUA-SFT-Action** (used in paper) | Action SFT data with direct tool call | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action) |
| **Fast-RUA-SFT-Action-Reasoning** | Action SFT data with concise reasoning before tool calls | [Download](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) | [Download](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) |
| **Fast-RUA-SFT-VQA** | Teacher data for optional 50:50 VQA co-training | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA) |

See [`sft/README.md`](sft/README.md) for data preparation and training details.

## Features

- **Full SFT + Online RL Infrastructure for Different VLM Backbones**: End-to-end SFT and online RL post-training infrastructure supporting multiple VLM backbones and model scales (**Qwen3.8-27B**, **Qwen3.5-9B**, **Qwen3.5-4B**), designed to extend cleanly to additional VLM foundation models.
- **Unified 3D Perception & Control Harness (`harness/`)**: Shared Python 3D perception and control interface supporting multiple simulation environments and physical robot deployment.
- **Real-Time Local Serving (`serving/`)**: Production-ready local vLLM (`serve_vllm.sh`) with `<1 s` DFlash2 speculative decoding by default (`SPEC_METHOD=dflash|mtp|none`, `serve_dflash.py`) and a local capture gateway (`local_gateway.py`).

## Repository Structure

```text
Fast-RUA/
├── harness/        # 3D perception & control Python harness (`src/rua_harness`, SAM3, prompts, sim & FR3 backends)
├── sft/            # Concise robot-use SFT + 50:50 VQA co-training, data preparation, DeepSpeed configs
├── rl/             # Online GRPO RL & LIBERO/RoboLab evaluation launchers
├── serving/        # Local vLLM serving with <1s DFlash2 speculative decoding (default) / MTP / standard vLLM, gateway
├── src/            # Core distributed RL, rollout & environment engine (`fast_rua`)
├── 3rdparty/       # Third-party RL patches (verl, LMCache)
├── scripts/        # Environment installation, checkpoint export & Ray cluster utilities
├── examples/       # Base model training & benchmark evaluation examples
└── docs/           # Installation and quickstart guides
```

## TODO

- [x] Release full SFT, online RL, local serving, and real-robot FR3 harness code
- [x] Release Fast-RUA model checkpoints (`27B-RL`, `27B-Real`, `27B-SFT`, `9B-SFT`, `4B-SFT`) on Hugging Face and ModelScope
- [ ] Explore and support additional open-source VLM foundation backbones with our SFT + RL infrastructure

## Community

[Fast-RUA WeChat groups · 微信交流群](https://roboterax.github.io/Fast-RUA/join/)

Scan to join **Group 2（二群）**. **Group 1（一群）** is invitation-only（仅限群成员邀请）.

<p>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-2"><img src="https://roboterax.github.io/Fast-RUA/join/group.jpg?v=aacf0ec3" alt="Fast-RUA 交流群 2 · Scan to join Group 2" width="300"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-1"><img src="https://roboterax.github.io/Fast-RUA/join/group-1.jpg?v=1cd5161a" alt="Fast-RUA 交流群（一群）· Group 1 is invitation-only" width="300"></a>
</p>

## Acknowledgements & License

This repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

We gratefully acknowledge the open-source projects that made Fast-RUA possible:
- Our distributed RL training and rollout codebase builds upon **[PEAR](https://github.com/mit-han-lab/pear)** (MIT-Han-Lab).
- Our 3D perception and control harness architecture builds upon **[HexaShell](https://github.com/HexaFuture/HexaShell)**.
- We also thank the teams behind **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, **[vLLM](https://github.com/vllm-project/vllm)**, **[SAM3](https://github.com/facebookresearch/sam3)**, **[verl](https://github.com/volcengine/verl)**, **[LMCache](https://github.com/LMCache/LMCache)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)**, **[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)**, **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[RoboCasa](https://github.com/robocasa/robocasa)**, and **[RoboLab](https://github.com/NVlabs/RoboLab)**.

## Citation

If you find Fast-RUA useful in your research, please cite our [paper](https://arxiv.org/abs/2612.06021)
([BibTeX](CITATION.bib)):

```bibtex
@misc{guo2026fastrua,
  title = {Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author = {Yanjiang Guo and Haodong Yan and Zhide Zhong and Tun Ban and
            Xiang Ji and Chenxin Liu and Yichen Liu and Qingzhou Lu and
            Yibo Ma and Chengming Shi and Qingyuan Yang and Puzhen Yuan and
            Shunkai Zhou and Xiang Zhu and Haoang Li and Jianyu Chen},
  year = {2026},
  eprint = {2612.06021},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.06021}
}
```
