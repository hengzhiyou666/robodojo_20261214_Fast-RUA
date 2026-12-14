# Quick Start

This guide walks through the complete **Fast-RUA** workflow: concise SFT + VQA co-training, online GRPO RL in LIBERO, local serving, and zero-shot benchmark / real-robot evaluation.

## Step 1: Supervised Fine-Tuning + 50:50 VQA Co-Training (`sft/`)

Prepare your robot-use demonstration dataset (`train.jsonl`, `val.jsonl`, `train.index.jsonl`) and optional VQA teacher snapshot (`answers.jsonl`, `answers.index`, `source.json`):

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # optional: 50:50 VQA co-training
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# Dry-run dataset & token supervision check (CPU-only)
bash sft/scripts/run_sft_qwen27b.sh --check-data

# Launch DeepSpeed ZeRO-2 training
bash sft/scripts/run_sft_qwen27b.sh
```

See [`sft/README.md`](../../sft/README.md) for full data preparation and co-training details.

## Step 2: Online GRPO RL in LIBERO (`rl/` + `src/fast_rua/`)

Start the Ray cluster across your trainer and rollout nodes (head/trainer node first):

```bash
export WORK_DIR=/path/to/fast-rua-work

# On the trainer / Ray head node:
bash scripts/start_ray_node.sh trainer

# On each rollout node:
export RAY_HEAD_IP=<trainer-node-ip>
bash rl/scripts/start_rollout_node.sh
```

Launch online GRPO RL initialized from your SFT checkpoint across all four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`):

```bash
export MODEL=/path/to/fast-rua-sft-checkpoint
export RUA_HARNESS_BENCH=libero   # or libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

Export an FSDP RL checkpoint to HuggingFace format for serving and evaluation:

```bash
bash scripts/export_checkpoint.sh /path/to/rl-run/ckpt/global_step_44 /path/to/exported-hf
```

## Step 3: Local Model Serving (`serving/`)

**Default — Standard vLLM (`TP=2`):**

```bash
MODEL_PATH=/path/to/exported-hf \
SERVED_NAME=fast-rua-qwen27b \
CUDA_VISIBLE_DEVICES=0,1 PORT=18080 \
  bash serving/serve_vllm.sh
```

**Optional — Sub-Second (`<1 s`) DFlash2 Speculative Decoding (B200 / real FR3):**

```bash
python3 serving/serve_dflash.py \
  --model /path/to/exported-hf \
  --draft-model /path/to/Qwen3.8-27B-DFlash2 \
  --served-model-name fast-rua-qwen27b-dflash \
  --gpu 0 --port 18426
```

## Step 4: Benchmark & Real-Robot Evaluation (`harness/`)

### LIBERO Evaluation

Use [`examples/eval/eval_libero.sh`](../../examples/eval/eval_libero.sh) for one-click local serving and evaluation. It defaults to DFlash2 speculative decoding (`SPEC_METHOD=dflash`); set `SPEC_METHOD=none` for standard vLLM without a draft model. See the Local Serving section of the [installation guide](installation.md) for setup details.

Simulator environments installed via `harness/scripts/setup/setup_*.sh` (`harness/.venvs/bench-*`) or `scripts/install.sh` (`$WORK_DIR/envs/*`) are auto-detected. Explicit environment variables take precedence over `harness/config/env.sh`, followed by default installation paths. Copy [`harness/config/env.example.sh`](../../harness/config/env.example.sh) to `harness/config/env.sh` to configure custom paths.

For multi-node Ray evaluation across all four LIBERO suites, use [`rl/scripts/eval_libero.sh`](../../rl/scripts/eval_libero.sh):

```bash
MODEL=./checkpoints/Fast-RUA-27B-RL \
WORK_DIR=/path/to/fast-rua-work \
RUA_HARNESS_BENCH=libero \
  bash rl/scripts/eval_libero.sh
```

See [`examples/eval/README.md`](../../examples/eval/README.md) for batch evaluation and other benchmarks, and [`rl/README.md`](../../rl/README.md) for cluster setup.

### RoboLab-120 Evaluation

[`examples/eval/eval_robolab.sh`](../../examples/eval/eval_robolab.sh) evaluates zero-shot transfer on held-out **[RoboLab-120](https://github.com/NVlabs/RoboLab)**. It uses the official `WRIST_LEFT` camera layout, 180-degree rotated wrist RGB-D, and native tabletop height, and auto-detects `$WORK_DIR/envs/robolab/bin/python`. Pass `CAMERA_LAYOUT=fr3 PROMPT_VARIANT=fr3` for FR3-aligned viewpoints.

The README example runs one episode. For the full 240-episode sweep, add `MODE=batch SEEDS="0,1" MAX_RUNNING=8` to the same command. See the [evaluation examples](../../examples/eval/README.md) for the complete invocation and remote-serving options.

### Other Simulation Benchmarks

| Benchmark | Launcher | Configuration |
| :--- | :--- | :--- |
| RoboTwin 2.0 | [`eval_robotwin.sh`](../../examples/eval/eval_robotwin.sh) | `TASK_CONFIG=demo_randomized` (default) or `demo_clean` |
| RoboCasa | [`eval_robocasa.sh`](../../examples/eval/eval_robocasa.sh) | Select `SPLIT`, `TASK`, and `SEED` |
| RoboDojo | [`eval_robodojo.sh`](../../examples/eval/eval_robodojo.sh) | Select `TASK`, `SEED`, and `LAYOUTS` |

All three support one-click local serving. See [`examples/eval/README.md`](../../examples/eval/README.md) for runnable commands and batch options.

### Manual Harness Execution

Ensure SAM3 is running (`http://127.0.0.1:18300`) and optionally start the local capture gateway:

```bash
python3 serving/local_gateway.py \
  --port 48710 \
  --model fast-rua-qwen27b \
  --upstream http://127.0.0.1:18080/v1/chat/completions \
  --temperature 0.0 --top-p 1.0
```

Run a single LIBERO or held-out RoboLab episode via the unified harness runner (set `OPENAI_API_KEY=dummy` for local serving):

```bash
# LIBERO (uses standard 512x512 Panda profile="libero" by default)
OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.benches.run \
  --bench libero --task libero_object_t0 --seed 0 \
  --python /path/to/libero-env/bin/python \
  --config path/to/settings.yml \
  --out ./results/libero_object_t0

# Held-out RoboLab (zero-shot transfer)
OPENAI_API_KEY=dummy PYTHONPATH=harness/src python3 -m rua_harness.benches.run \
  --bench robolab --task BowlInBinTask --seed 0 \
  --python /path/to/robolab-env/bin/python \
  --config path/to/settings.yml \
  --out ./results/robolab_bowl
```

For physical Franka Research 3 deployment and the custom simulation tasks used in `Fast-RUA-27B-Real`, see [`docs/real_robot.md`](../real_robot.md).
