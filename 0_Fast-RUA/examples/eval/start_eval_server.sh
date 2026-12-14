#!/usr/bin/env bash
# Unified Fast-RUA evaluation backend launcher:
#   1) SAM3 3D perception service (harness/scripts/sam3_service.sh)
#   2) vLLM model server (serving/serve_vllm.sh) — defaults to SPEC_METHOD=dflash
#      (also supports SPEC_METHOD=mtp or SPEC_METHOD=none)
#   3) Local OpenAI-compatible capture gateway (serving/local_gateway.py)
#
# Usage (default: DFlash2 speculative decoding):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#   bash examples/eval/start_eval_server.sh
#
# Alternative decoding backends:
#   SPEC_METHOD=mtp  MODEL_PATH=/path/to/ckpt-with-mtp ... bash examples/eval/start_eval_server.sh
#   SPEC_METHOD=none MODEL_PATH=./checkpoints/Fast-RUA-27B-RL ... bash examples/eval/start_eval_server.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env

: "${MODEL_PATH:?Set MODEL_PATH to a local HuggingFace checkpoint directory}"
SERVED_NAME=${SERVED_NAME:-fast-rua-qwen27b}
SPEC_METHOD=${SPEC_METHOD:-dflash}             # dflash (default) | mtp | none
DRAFT_MODEL=${DRAFT_MODEL:-}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-}

VLLM_GPUS=${VLLM_GPUS:-0,1}
VLLM_PORT=${VLLM_PORT:-18080}
GW_PORT=${GW_PORT:-48710}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}

START_SAM3=${START_SAM3:-1}
SAM3_GPU=${SAM3_GPU:-0}
SAM3_PORT=${SAM3_PORT:-18300}
SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-}

LOG_DIR=${LOG_DIR:-$ROOT/runs/eval_server_logs}
PYTHON_BIN=${PYTHON_BIN:-${RUA_HARNESS_PYTHON:-python3}}
mkdir -p "$LOG_DIR"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

if [[ "$START_SAM3" == "1" ]]; then
  : "${SAM3_CHECKPOINT_PATH:?Set SAM3_CHECKPOINT_PATH=/path/to/sam3.pt (or START_SAM3=0 if already running)}"
  echo "[eval-server] Starting SAM3 on GPU $SAM3_GPU port $SAM3_PORT..."
  SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT_PATH" \
    bash "$ROOT/harness/scripts/sam3_service.sh" start "$SAM3_GPU" "$SAM3_PORT"
fi

echo "[eval-server] Starting vLLM ($SERVED_NAME, SPEC_METHOD=$SPEC_METHOD) on GPUs $VLLM_GPUS port $VLLM_PORT..."
CUDA_VISIBLE_DEVICES="$VLLM_GPUS" \
MODEL_PATH="$MODEL_PATH" \
SERVED_NAME="$SERVED_NAME" \
PORT="$VLLM_PORT" \
SPEC_METHOD="$SPEC_METHOD" \
DRAFT_MODEL="$DRAFT_MODEL" \
NUM_SPECULATIVE_TOKENS="$NUM_SPECULATIVE_TOKENS" \
TEMPERATURE="$TEMPERATURE" \
TOP_P="$TOP_P" \
PYTHON_BIN="$PYTHON_BIN" \
  bash "$ROOT/serving/serve_vllm.sh" > "$LOG_DIR/vllm.log" 2>&1 &
PIDS+=($!)

echo "[eval-server] Waiting for vLLM health on http://127.0.0.1:${VLLM_PORT}/v1/models..."
"$PYTHON_BIN" - "$VLLM_PORT" "${PIDS[-1]}" <<'PY'
import os, sys, time, urllib.request

port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 600:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"vLLM process (pid={pid}) exited early; inspect vllm.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            if r.status == 200:
                print(f"[eval-server] vLLM ready in {time.time() - t0:.1f}s")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
sys.exit("Timed out waiting for vLLM")
PY

echo "[eval-server] Starting local gateway on ${GW_HOST:-127.0.0.1}:${GW_PORT} (API_BASE=http://${GW_HOST:-127.0.0.1}:${GW_PORT}/v1)..."
"$PYTHON_BIN" -u "$ROOT/serving/local_gateway.py" \
  --host "${GW_HOST:-127.0.0.1}" \
  --port "$GW_PORT" \
  --model "$SERVED_NAME" \
  --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
  --records-dir "$LOG_DIR/gateway_records" \
  --temperature "$TEMPERATURE" \
  --top-p "$TOP_P" \
  > "$LOG_DIR/gateway.log" 2>&1 &
PIDS+=($!)

echo "[eval-server] Ready!"
echo "  API_BASE=http://127.0.0.1:${GW_PORT}/v1"
echo "  MODEL=${SERVED_NAME}"
echo "  SAM3_URL=http://127.0.0.1:${SAM3_PORT}"
echo "  SPEC_METHOD=${SPEC_METHOD}"
wait
