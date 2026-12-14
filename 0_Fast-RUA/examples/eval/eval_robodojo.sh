#!/usr/bin/env bash
# Evaluate a Fast-RUA checkpoint on RoboDojo using the 3D rua_harness policy server
# (XPolicyLab/policy/RuaHarness).
#
# Mode A — One-click (set MODEL_PATH; auto-starts SAM3 + vLLM [default: DFlash2] + gateway):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   TASK=general_pickup SEED=0 LAYOUTS=10 GPU=0 \
#   bash examples/eval/eval_robodojo.sh
#
# Mode B — Reuse an already-running server (omit MODEL_PATH; set API_BASE / MODEL):
#   API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-qwen27b \
#   TASK=general_pickup SEED=0 LAYOUTS=10 GPU=0 \
#   bash examples/eval/eval_robodojo.sh
#
# Batch mode (populate harness/logs/<RUN_NAME>.todo with "TASK SEED LAYOUT" lines first):
#   MODE=batch RUN_NAME=robodojo_eval MAX_RUNNING=4 ... bash examples/eval/eval_robodojo.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

MODE=${MODE:-single}                       # single | batch
MAX_TURNS=${MAX_TURNS:-100}
BUDGET_S=${BUDGET_S:-5400}
IMAGES_MAX=${IMAGES_MAX:-20}
IMAGES_LOW=${IMAGES_LOW:-14}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_robodojo}

start_eval_backend_if_needed

export OPENAI_API_KEY=${OPENAI_API_KEY:-local-eval}
export RUA_HARNESS_API=openai
export RUA_HARNESS_API_BASE="$API_BASE"
export RUA_HARNESS_MODEL="$MODEL"
export RUA_HARNESS_SAM3_URL="$SAM3_URL"
export RUA_HARNESS_RESPONSES=false
export RUA_HARNESS_STREAM=false
export RUA_HARNESS_REASONING_EFFORT=""
export RUA_HARNESS_MAX_TURNS="$MAX_TURNS"
export RUA_HARNESS_BUDGET_S="$BUDGET_S"
export RUA_HARNESS_IMAGES_MAX="$IMAGES_MAX"
export RUA_HARNESS_IMAGES_LOW="$IMAGES_LOW"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}

if [[ "$MODE" == "batch" ]]; then
  RUN_NAME=${RUN_NAME:?Set RUN_NAME with a populated harness/logs/<RUN_NAME>.todo list}
  MAX_RUNNING=${MAX_RUNNING:-4}
  export GPUS="${GPUS:-$SIM_GPUS}"
  bash "$HARNESS/scripts/batch.sh" "$RUN_NAME" "$MAX_RUNNING"
  exit $?
fi

TASK=${TASK:-general_pickup}
SEED=${SEED:-0}
LAYOUTS=${LAYOUTS:-10}
GPU=${GPU:-$EGL}
EVAL_NUM=${EVAL_NUM:-1}
NAME=${NAME:-${TASK}_s${SEED}_l${LAYOUTS//,/-}_$(date +%m%d_%H%M%S)}

bash "$HARNESS/scripts/run_one.sh" "$TASK" "$SEED" "$LAYOUTS" "$GPU" "$EVAL_NUM" "$NAME"
