# Evaluation (`examples/eval/`)

All Fast-RUA robotic evaluations run through the unified **3D perception & control harness (`harness/` -> `rua_harness`)** with **one-click local serving** (**DFlash2** speculative decoding by default via `SPEC_METHOD=dflash`, or `SPEC_METHOD=mtp` / `SPEC_METHOD=none`).

## Overview

| Script | Benchmark / Target | Backend | Default Perception | Mode |
| :--- | :--- | :--- | :--- | :--- |
| [`eval_libero.sh`](eval_libero.sh) | LIBERO / LIBERO-Robotiq | `rua_harness.benches.run --bench libero` | RGB-D (`depth=true`) | Single / Batch |
| [`eval_robolab.sh`](eval_robolab.sh) | NVlabs/RoboLab-120 | `rua_harness.benches.run --bench robolab` | RGB-D (`depth=true`) | Single / Batch |
| [`eval_robotwin.sh`](eval_robotwin.sh) | RoboTwin 2.0 (`demo_randomized` & `demo_clean`) | `rua_harness.benches.run --bench robotwin` | Pure RGB (`depth=false`) | Single / Batch |
| [`eval_robocasa.sh`](eval_robocasa.sh) | RoboCasa (`pretrain` / `pretrain50`, 50 tasks) | `rua_harness.benches.run --bench robocasa` | RGB-D (`depth=true`) | Single / Batch |
| [`eval_robodojo.sh`](eval_robodojo.sh) | RoboDojo (`RuaHarness` policy server) | `harness/scripts/run_one.sh` & `batch.sh` | RGB + SAM3 | Single / Batch |
| [`eval_franka_real.sh`](eval_franka_real.sh) | Real Franka Research 3 (FR3 + Robotiq 2F-85) | `rua_harness.real.franka --robolab` | ZED RGB-D (`depth=true`) | Read-only / Live |
| [`eval_general.sh`](eval_general.sh) | General VLM & reasoning benchmarks | EvalScope + vLLM | — | Serve + Run |

> For multi-node Ray cluster evaluation across all 4 LIBERO suites, use [`rl/scripts/eval_libero.sh`](../../rl/scripts/eval_libero.sh).

---

## One-Click Mode (Default) vs. Persistent / Remote Server

Every `eval_*.sh` script supports two modes automatically via [`_common.sh`](_common.sh):

- **One-Click Mode (set `MODEL_PATH`)**: automatically launches **SAM3**, **vLLM (`SPEC_METHOD=dflash` by default)**, and **`local_gateway.py`** on the same machine, waits until healthy, runs the evaluation, and cleans up on exit.
  - **Automatic Server/Client GPU Isolation**: on multi-GPU hosts (`>=3` GPUs), `_common.sh` automatically assigns `VLLM_GPUS=0,1` (server) and places `SIM_GPUS` / `EGL` / `SAM3_GPU` on the remaining GPUs (`2..N-1`) so vLLM and simulators never collide; on 2-GPU hosts it splits `VLLM_GPUS=0` and `SIM_GPUS=SAM3_GPU=1`; on 1-GPU workstations (e.g., single B200) it shares GPU `0` and automatically lowers `GPU_MEM_UTIL=0.65`. You can override `VLLM_GPUS`, `SIM_GPUS`, `EGL`, and `SAM3_GPU` explicitly at any time.
  - Download [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) locally (`huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2`) and pass `DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2` for default DFlash2 speculative decoding (not auto-downloaded).
  - Default sampling: simulation benchmarks use **`TEMPERATURE=1.0, TOP_P=0.95`** (matching `src/fast_rua/configs/embodied.yaml`); real-robot FR3 (`eval_franka_real.sh`) uses **`TEMPERATURE=0.35, TOP_P=0.9`**.
  - Or pass `SPEC_METHOD=mtp` (for checkpoints retaining MTP weights) / `SPEC_METHOD=none` (standard vLLM).
- **Reuse Persistent / Remote Server (omit `MODEL_PATH`)**: connects directly to an already-running `API_BASE` (`http://127.0.0.1:48710/v1`) and `SAM3_URL` (`http://127.0.0.1:18300`).

Standard simulator and serving environments installed via `harness/scripts/setup/setup_*.sh` (`harness/.venvs/bench-*`) or `scripts/install.sh` (`$WORK_DIR/envs/*`) are **auto-detected** (precedence: explicit CLI env vars > `harness/config/env.sh` > default install paths). Copy [`harness/config/env.example.sh`](../../harness/config/env.example.sh) to `harness/config/env.sh` only if you want to pin custom paths once.

---

## Benchmark Examples (One-Click)

### LIBERO / LIBERO-Robotiq

```bash
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh
```

### NVlabs/RoboLab-120

Uses official NVlabs/RoboLab defaults (`CAMERA_LAYOUT=left`, native tabletop height, 180-degree rotated wrist RGB-D). Pass `CAMERA_LAYOUT=fr3 PROMPT_VARIANT=fr3` for FR3-aligned viewpoints.

```bash
# Single task (or add MODE=batch SEEDS="0,1" MAX_RUNNING=8 for full 240-episode sweep)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
WORK_DIR=/path/to/fast-rua-work \
TASK=AnimalsInBinTask SEED=0 \
  bash examples/eval/eval_robolab.sh
```

### RoboTwin 2.0 (`demo_randomized` & `demo_clean`)

`Fast-RUA-SFT-Action` RoboTwin traces were collected with **`DEPTH=false`** (pure RGB multi-view stereo + SAM3 via `TwinScene`). Set `TASK_CONFIG=demo_randomized` (default) or `TASK_CONFIG=demo_clean`.

```bash
# Single episode (or add MODE=batch SEEDS_PER_TASK=5 MAX_RUNNING=12 for 50x5=250 episodes)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK_CONFIG=demo_randomized TASK=adjust_bottle SEED=100000 \
  bash examples/eval/eval_robotwin.sh
```

### RoboCasa

```bash
# Single episode (or add MODE=batch TASK_SET=all SEEDS="20,21,22" MAX_RUNNING=8)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
SPLIT=pretrain TASK=CloseFridge SEED=20 \
  bash examples/eval/eval_robocasa.sh
```

### RoboDojo

```bash
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=general_pickup SEED=0 LAYOUTS=10 GPU=0 \
  bash examples/eval/eval_robodojo.sh
```

### Real Franka Research 3 (FR3 + Robotiq 2F-85)

Assumes the GPU and FR3 controller run on the same workstation by default (see [`docs/real_robot.md`](../../docs/real_robot.md) for calibration and the 7 paper task skills).

```bash
# 1) Read-only safety & camera check (no robot motion, no model server needed)
ROBOT_CONFIG=harness/config/fr3.local.json \
  bash examples/eval/eval_franka_real.sh

# 2) Same-machine one-click live execution (press 'q' or Ctrl+C to stop safely)
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math \
TASK="Solve the equation on the whiteboard and write the answer." \
  bash examples/eval/eval_franka_real.sh
```

---

## Optional: Split Client / Server Deployment (Remote GPU Server)

If the GPU server (running vLLM + SAM3) and the robot or simulator client are on **different machines**, start the server once on the GPU host and tunnel ports `48710` & `18300` to the client:

```bash
# 1) On the GPU server:
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
  bash examples/eval/start_eval_server.sh

# 2) On the client workstation (forwards localhost:48710 and localhost:18300):
REMOTE_HOST=user@gpu-server-ip bash examples/eval/connect_remote_server.sh

# 3) On the client workstation (omit MODEL_PATH to reuse the tunneled remote server):
ALLOW_MOTION=1 ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math TASK="..." \
  bash examples/eval/eval_franka_real.sh
```

---

## General VLM Benchmarks (EvalScope)

```bash
export WORK_DIR=/path/to/work MODEL=./checkpoints/Fast-RUA-27B-RL NAME=fast-rua-27b-rl RUN=./runs/eval_general
export GPU=h100    # h100 / b200 / gb300

bash examples/eval/eval_general.sh serve                             # on GPU node(s)
bash examples/eval/eval_general.sh run <host>:8000,<host>:8001,...   # on driver
```
