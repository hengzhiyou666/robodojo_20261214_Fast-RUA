#!/usr/bin/env bash
# Evaluate a Fast-RUA checkpoint on NVlabs/RoboLab-120 using the 3D rua_harness.
# Uses official NVlabs/RoboLab camera (WRIST_LEFT), 180-degree rotated wrist RGB-D, and native tabletop height by default.
#
# Mode A — One-click (set MODEL_PATH; auto-starts SAM3 + vLLM [default: DFlash2] + gateway;
#   RoboLab Python auto-detected from $WORK_DIR/envs/robolab or harness/config/env.sh):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   WORK_DIR=/path/to/fast-rua-work \
#   TASK=AnimalsInBinTask SEED=0 bash examples/eval/eval_robolab.sh
#
# Mode B — Reuse an already-running server (omit MODEL_PATH; set API_BASE / MODEL):
#   API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-qwen27b \
#   WORK_DIR=/path/to/fast-rua-work \
#   TASK=AnimalsInBinTask SEED=0 bash examples/eval/eval_robolab.sh
#
# Full 120-task batch (e.g. 2 seeds = 240 episodes):
#   MODE=batch RUN_NAME=robolab120_s01 MAX_RUNNING=8 SEEDS="0,1" ... bash examples/eval/eval_robolab.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

MODE=${MODE:-single}                       # single | batch
CAMERA_LAYOUT=${CAMERA_LAYOUT:-left}       # left (official default) | right | fr3
WRIST_ROTATE_180=${WRIST_ROTATE_180:-true} # true (default) | false
HEIGHT_SEED=${HEIGHT_SEED:-}               # empty (native tabletop height) | integer
PROMPT_VARIANT=${PROMPT_VARIANT:-}         # empty (official prompt) | fr3
DEPTH=${DEPTH:-true}
MAX_TURNS=${MAX_TURNS:-60}
BUDGET_S=${BUDGET_S:-1800}
IMAGES_MAX=${IMAGES_MAX:-20}
IMAGES_LOW=${IMAGES_LOW:-14}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_robolab}

start_eval_backend_if_needed

export OPENAI_API_KEY=${OPENAI_API_KEY:-local-eval}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}

if [[ "$MODE" == "batch" ]]; then
  RUN_NAME=${RUN_NAME:-robolab120_$(date +%Y%m%d_%H%M%S)}
  MAX_RUNNING=${MAX_RUNNING:-4}
  SEEDS=${SEEDS:-"0"}
  ROBOLAB_VAL=${ROBOLAB_VAL:-$ROOT/src/fast_rua/envs/rua_harness/configs/robolab_val.json}
  mkdir -p "$HARNESS/logs"
  TODO="$HARNESS/logs/${RUN_NAME}.todo"
  if [[ ! -s "$TODO" ]]; then
    "$PYTHON" - "$ROBOLAB_VAL" "$SEEDS" "$TODO" <<'PY'
import json, sys
from pathlib import Path

tasks = json.loads(Path(sys.argv[1]).read_text())["env"]["task"]
seeds = [int(s) for s in sys.argv[2].split(",") if s.strip()]
lines = [f"robolab {task} {seed}" for task in tasks for seed in seeds]
Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} RoboLab episodes to {sys.argv[3]}")
PY
  fi
  export RUA_HARNESS_API=openai
  export RUA_HARNESS_API_BASE="$API_BASE"
  export RUA_HARNESS_MODEL="$MODEL"
  export RUA_HARNESS_SAM3_URL="$SAM3_URL"
  export RUA_HARNESS_RESPONSES=false
  export RUA_HARNESS_STREAM=false
  export RUA_HARNESS_REASONING_EFFORT=""
  export RUA_HARNESS_DEPTH="$DEPTH"
  export RUA_HARNESS_MAX_TURNS="$MAX_TURNS"
  export RUA_HARNESS_BUDGET_S="$BUDGET_S"
  export RUA_HARNESS_IMAGES_MAX="$IMAGES_MAX"
  export RUA_HARNESS_IMAGES_LOW="$IMAGES_LOW"
  export GPUS="${GPUS:-$SIM_GPUS}"
  extra_args=(--camera-layout "$CAMERA_LAYOUT")
  if [[ "$WRIST_ROTATE_180" == "true" ]]; then
    extra_args+=(--wrist-rotate-180)
  elif [[ "$WRIST_ROTATE_180" == "false" ]]; then
    extra_args+=(--no-wrist-rotate-180)
  fi
  if [[ -n "$HEIGHT_SEED" ]]; then
    extra_args+=(--height-seed "$HEIGHT_SEED")
  fi
  if [[ -n "$PROMPT_VARIANT" ]]; then
    extra_args+=(--prompt-variant "$PROMPT_VARIANT")
  fi
  export EXTRA_ARGS="${extra_args[*]}${EXTRA_ARGS:+ $EXTRA_ARGS}"
  export RUA_HARNESS_PYTHON="$PYTHON"
  bash "$HARNESS/scripts/bench_batch.sh" "$RUN_NAME" "$MAX_RUNNING"
  exit $?
fi

TASK=${TASK:-AnimalsInBinTask}
SEED=${SEED:-0}
: "${RUA_HARNESS_ROBOLAB_PYTHON:?RoboLab Python not found (run WORK_DIR=... bash scripts/install.sh robolab, set WORK_DIR, or set RUA_HARNESS_ROBOLAB_PYTHON)}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$EGL"
export ROBOLAB_RENDER_GPU="$EGL"

CMD=(
  "$PYTHON" -u -m rua_harness.benches.run
  --bench robolab
  --task "$TASK"
  --seed "$SEED"
  --camera-layout "$CAMERA_LAYOUT"
  --python "$RUA_HARNESS_ROBOLAB_PYTHON"
  --egl "$EGL"
  --out "$OUT_DIR"
  --set api=openai
  --set "api_base=$API_BASE"
  --set "model=$MODEL"
  --set "sam3_url=$SAM3_URL"
  --set responses=false
  --set stream=false
  --set reasoning_effort=
  --set "depth=$DEPTH"
  --set "max_turns=$MAX_TURNS"
  --set "budget_s=$BUDGET_S"
  --set "images_max=$IMAGES_MAX"
  --set "images_low=$IMAGES_LOW"
)
if [[ -n "${RUA_HARNESS_ROBOLAB_ENV:-}" ]]; then
  CMD+=(--env-file "$RUA_HARNESS_ROBOLAB_ENV")
fi
if [[ "$WRIST_ROTATE_180" == "true" ]]; then
  CMD+=(--wrist-rotate-180)
elif [[ "$WRIST_ROTATE_180" == "false" ]]; then
  CMD+=(--no-wrist-rotate-180)
fi
if [[ -n "$HEIGHT_SEED" ]]; then
  CMD+=(--height-seed "$HEIGHT_SEED")
fi
if [[ -n "$PROMPT_VARIANT" ]]; then
  CMD+=(--prompt-variant "$PROMPT_VARIANT")
fi

"${CMD[@]}" "$@"
