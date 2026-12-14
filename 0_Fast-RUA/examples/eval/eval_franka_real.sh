#!/usr/bin/env bash
# Evaluate / deploy Fast-RUA-27B-Real on a physical Franka Research 3 (FR3) + Robotiq 2F-85
# using the 3D rua_harness real-robot backend (see docs/real_robot.md for calibration & safety).
#
# By default, this script runs a READ-ONLY hardware & camera sanity check (no robot motion).
# Set ALLOW_MOTION=1 explicitly for live execution (press 'q' or Ctrl+C at any time for a safe stop).
#
# 1) Read-only safety check (no model server needed):
#   ROBOT_CONFIG=harness/config/fr3.local.json bash examples/eval/eval_franka_real.sh
#
# 2) Mode A — Same-machine one-click live execution (auto-starts SAM3 + DFlash2 vLLM + gateway):
#   ALLOW_MOTION=1 \
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   ROBOT_CONFIG=harness/config/fr3.local.json \
#   TASK_SKILL=write_whiteboard_math \
#   TASK="Solve the equation on the whiteboard and write the answer." \
#   bash examples/eval/eval_franka_real.sh
#
# 3) Mode B — Split Client/Server (when GPU server runs on another machine; see connect_remote_server.sh):
#   ALLOW_MOTION=1 ROBOT_CONFIG=harness/config/fr3.local.json \
#   API_BASE=http://127.0.0.1:48710/v1 SAM3_URL=http://127.0.0.1:18300 \
#   TASK_SKILL=write_whiteboard_math TASK="..." \
#   bash examples/eval/eval_franka_real.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

ROBOT_CONFIG=${ROBOT_CONFIG:-$HARNESS/config/fr3.local.json}
SETTINGS_CONFIG=${SETTINGS_CONFIG:-$HARNESS/config/franka.settings.local.json}
ALLOW_MOTION=${ALLOW_MOTION:-0}
TASK_SKILL=${TASK_SKILL:-}
TASK=${TASK:-}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_franka_real}

export OPENAI_API_KEY=${OPENAI_API_KEY:-dummy}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}

if [[ ! -f "$ROBOT_CONFIG" ]]; then
  echo "Missing robot config: $ROBOT_CONFIG" >&2
  echo "Copy $HARNESS/config/fr3.example.json -> $HARNESS/config/fr3.local.json first (see docs/real_robot.md)." >&2
  exit 2
fi

if [[ "$ALLOW_MOTION" != "1" ]]; then
  echo "[eval_franka_real] Running READ-ONLY check (set ALLOW_MOTION=1 for live robot motion)."
  "$PYTHON" -u -m rua_harness.real.franka \
    --robolab \
    --robot-config "$ROBOT_CONFIG" \
    --check "$@"
  exit $?
fi

if [[ ! -f "$SETTINGS_CONFIG" ]]; then
  SETTINGS_CONFIG=$HARNESS/config/franka.settings.example.json
fi

: "${TASK:?Set TASK to the natural-language instruction for the physical FR3 robot}"

# Default real-robot serving uses single-GPU DFlash2 low-latency config with mild sampling
VLLM_GPUS=${VLLM_GPUS:-0}
TEMPERATURE=${TEMPERATURE:-0.35}
TOP_P=${TOP_P:-0.9}
start_eval_backend_if_needed

export RUA_HARNESS_API_BASE="$API_BASE"
export RUA_HARNESS_MODEL="$MODEL"
export RUA_HARNESS_SAM3_URL="$SAM3_URL"

CMD=(
  "$PYTHON" -u -m rua_harness.real.franka
  --robolab
  --allow-motion
  --manual-stop
  --robot-config "$ROBOT_CONFIG"
  --config "$SETTINGS_CONFIG"
  --task "$TASK"
)
if [[ -n "$TASK_SKILL" ]]; then
  CMD+=(--task-skill "$TASK_SKILL")
fi

"${CMD[@]}" "$@"
