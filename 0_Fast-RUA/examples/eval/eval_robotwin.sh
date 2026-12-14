#!/usr/bin/env bash
# Evaluate a Fast-RUA checkpoint on RoboTwin 2.0 (demo_randomized or demo_clean)
# using the 3D rua_harness (DEPTH=false RGB-only default matches Fast-RUA-SFT-Action).
#
# Mode A — One-click (set MODEL_PATH; auto-starts SAM3 + vLLM [default: DFlash2] + gateway;
#   simulator Python/env auto-detected from harness/.venvs/bench-robotwin):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   TASK_CONFIG=demo_randomized TASK=adjust_bottle SEED=100000 \
#   bash examples/eval/eval_robotwin.sh
#
# Mode B — Reuse an already-running server (omit MODEL_PATH; set API_BASE / MODEL):
#   API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-qwen27b \
#   TASK_CONFIG=demo_clean TASK=adjust_bottle SEED=100001 \
#   bash examples/eval/eval_robotwin.sh
#
# Batch mode (50 tasks x 5 seeds = 250 episodes):
#   MODE=batch TASK_CONFIG=demo_randomized SEEDS_PER_TASK=5 RUN_NAME=robotwin_rand250 \
#   MAX_RUNNING=12 ... bash examples/eval/eval_robotwin.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

MODE=${MODE:-single}                             # single | batch
TASK_CONFIG=${TASK_CONFIG:-demo_randomized}      # demo_randomized | demo_clean
DEPTH=${DEPTH:-false}                            # false (RGB-only, matches SFT training) | true
MAX_TURNS=${MAX_TURNS:-40}
BUDGET_S=${BUDGET_S:-7200}
IMAGES_MAX=${IMAGES_MAX:-20}
IMAGES_LOW=${IMAGES_LOW:-14}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_robotwin_${TASK_CONFIG}}

start_eval_backend_if_needed

export OPENAI_API_KEY=${OPENAI_API_KEY:-local-eval}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export RUA_ROBOTWIN_TASK_CONFIG="$TASK_CONFIG"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}

if [[ "$MODE" == "batch" ]]; then
  RUN_NAME=${RUN_NAME:-robotwin_${TASK_CONFIG}_$(date +%Y%m%d_%H%M%S)}
  MAX_RUNNING=${MAX_RUNNING:-6}
  SEEDS_PER_TASK=${SEEDS_PER_TASK:-5}
  SEED_FILE=${SEED_FILE:-$HARNESS/src/rua_harness/benches/robotwin/seeds.json}
  mkdir -p "$HARNESS/logs"
  TODO="$HARNESS/logs/${RUN_NAME}.todo"
  if [[ ! -s "$TODO" ]]; then
    "$PYTHON" - "$SEED_FILE" "$SEEDS_PER_TASK" "$TODO" <<'PY'
import json, sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())["tasks"]
n_seeds = int(sys.argv[2])
lines = [
    f"robotwin {task} {seed}"
    for task in sorted(data)
    for seed in data[task]["test"][:n_seeds]
]
Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} RoboTwin episodes to {sys.argv[3]}")
PY
  fi
  export RUA_HARNESS_API=openai
  export RUA_HARNESS_API_BASE="$API_BASE"
  export RUA_HARNESS_MODEL="$MODEL"
  export RUA_HARNESS_SAM3_URL="$SAM3_URL"
  export RUA_HARNESS_RESPONSES=false
  export RUA_HARNESS_STREAM=false
  export RUA_HARNESS_REASONING_EFFORT=""
  export RUA_HARNESS_SKILLS=false
  export RUA_HARNESS_DEPTH="$DEPTH"
  export RUA_HARNESS_MAX_TURNS="$MAX_TURNS"
  export RUA_HARNESS_BUDGET_S="$BUDGET_S"
  export RUA_HARNESS_IMAGES_MAX="$IMAGES_MAX"
  export RUA_HARNESS_IMAGES_LOW="$IMAGES_LOW"
  export RUA_ROBOTWIN_TASK_CONFIG="$TASK_CONFIG"
  export GPUS="${GPUS:-$SIM_GPUS}"
  export RUA_HARNESS_PYTHON="$PYTHON"
  bash "$HARNESS/scripts/bench_batch.sh" "$RUN_NAME" "$MAX_RUNNING"
  exit $?
fi

TASK=${TASK:-adjust_bottle}
SEED=${SEED:-100000}
: "${RUA_HARNESS_ROBOTWIN_PYTHON:?RoboTwin Python not found (run harness/scripts/setup/setup_robotwin.sh or set RUA_HARNESS_ROBOTWIN_PYTHON)}"

CMD=(
  "$PYTHON" -u -m rua_harness.benches.run
  --bench robotwin
  --task "$TASK"
  --seed "$SEED"
  --python "$RUA_HARNESS_ROBOTWIN_PYTHON"
  --egl "$EGL"
  --out "$OUT_DIR"
  --set api=openai
  --set "api_base=$API_BASE"
  --set "model=$MODEL"
  --set "sam3_url=$SAM3_URL"
  --set responses=false
  --set stream=false
  --set reasoning_effort=
  --set skills=false
  --set "depth=$DEPTH"
  --set "max_turns=$MAX_TURNS"
  --set "budget_s=$BUDGET_S"
  --set "images_max=$IMAGES_MAX"
  --set "images_low=$IMAGES_LOW"
)
if [[ -n "${RUA_HARNESS_ROBOTWIN_ENV:-}" ]]; then
  CMD+=(--env-file "$RUA_HARNESS_ROBOTWIN_ENV")
fi

"${CMD[@]}" "$@"
