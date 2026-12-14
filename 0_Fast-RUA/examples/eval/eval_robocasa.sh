#!/usr/bin/env bash
# Evaluate a Fast-RUA checkpoint on RoboCasa (50 target tasks, pretrain / pretrain50)
# using the 3D rua_harness.
#
# Mode A — One-click (set MODEL_PATH; auto-starts SAM3 + vLLM [default: DFlash2] + gateway;
#   simulator Python/env auto-detected from harness/.venvs/bench-robocasa):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   SPLIT=pretrain TASK=CloseFridge SEED=20 bash examples/eval/eval_robocasa.sh
#
# Mode B — Reuse an already-running server (omit MODEL_PATH; set API_BASE / MODEL):
#   API_BASE=http://127.0.0.1:48710/v1 MODEL=fast-rua-qwen27b \
#   SPLIT=pretrain TASK=CloseFridge SEED=20 bash examples/eval/eval_robocasa.sh
#
# Batch mode across all 50 target tasks:
#   MODE=batch SPLIT=pretrain SEEDS="20,21,22" RUN_NAME=robocasa_eval MAX_RUNNING=8 \
#   ... bash examples/eval/eval_robocasa.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env
PYTHON=${RUA_HARNESS_PYTHON:-python3}

MODE=${MODE:-single}                       # single | batch
SPLIT=${SPLIT:-${RUA_HARNESS_ROBOCASA_SPLIT:-pretrain}}  # pretrain (RoboCasa official) | pretrain50
TASK_SET=${TASK_SET:-all}                  # all | atomic_seen | composite_seen | composite_unseen
DEPTH=${DEPTH:-true}
IMAGES_MAX=${IMAGES_MAX:-20}
IMAGES_LOW=${IMAGES_LOW:-14}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_robocasa_${SPLIT}}

start_eval_backend_if_needed

export OPENAI_API_KEY=${OPENAI_API_KEY:-local-eval}
export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
export RUA_HARNESS_ROBOCASA_SPLIT="$SPLIT"
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}

if [[ "$MODE" == "batch" ]]; then
  RUN_NAME=${RUN_NAME:-robocasa_${SPLIT}_$(date +%Y%m%d_%H%M%S)}
  MAX_RUNNING=${MAX_RUNNING:-4}
  SEEDS=${SEEDS:-"20,21,22"}
  mkdir -p "$HARNESS/logs"
  TODO="$HARNESS/logs/${RUN_NAME}.todo"
  if [[ ! -s "$TODO" ]]; then
    "$PYTHON" - "$TASK_SET" "$SEEDS" "$TODO" <<'PY'
import sys
from pathlib import Path
from rua_harness.benches.robocasa import protocol as P

task_set = sys.argv[1]
seeds = [int(s) for s in sys.argv[2].split(",") if s.strip()]
sets = list(P.TASKS.keys()) if task_set == "all" else [task_set]
lines = [
    f"robocasa {task} {seed}"
    for key in sets
    for task, _ in P.TASKS[key]
    for seed in seeds
]
Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} RoboCasa episodes ({task_set}) to {sys.argv[3]}")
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
  export RUA_HARNESS_IMAGES_MAX="$IMAGES_MAX"
  export RUA_HARNESS_IMAGES_LOW="$IMAGES_LOW"
  export GPUS="${GPUS:-$SIM_GPUS}"
  export RUA_HARNESS_PYTHON="$PYTHON"
  export EXTRA_ARGS="--split ${SPLIT}${EXTRA_ARGS:+ $EXTRA_ARGS}"
  bash "$HARNESS/scripts/bench_batch.sh" "$RUN_NAME" "$MAX_RUNNING"
  exit $?
fi

TASK=${TASK:-CloseFridge}
SEED=${SEED:-20}
: "${RUA_HARNESS_ROBOCASA_PYTHON:?RoboCasa Python not found (run harness/scripts/setup/setup_robocasa.sh or set RUA_HARNESS_ROBOCASA_PYTHON)}"

CMD=(
  "$PYTHON" -u -m rua_harness.benches.run
  --bench robocasa
  --task "$TASK"
  --seed "$SEED"
  --split "$SPLIT"
  --python "$RUA_HARNESS_ROBOCASA_PYTHON"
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
  --set "images_max=$IMAGES_MAX"
  --set "images_low=$IMAGES_LOW"
)
if [[ -n "${RUA_HARNESS_ROBOCASA_ENV:-}" ]]; then
  CMD+=(--env-file "$RUA_HARNESS_ROBOCASA_ENV")
fi

"${CMD[@]}" "$@"
