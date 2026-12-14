#!/usr/bin/env bash
# Serve a Fast-RUA checkpoint with vLLM in non-thinking tool-calling mode.
# Supports speculative decoding via SPEC_METHOD:
#   - dflash (default): DFlash2 external draft model (requires DRAFT_MODEL=/path/to/DFlash2)
#   - mtp:              vLLM native Multi-Token Prediction (requires a checkpoint retaining MTP weights)
#   - none:             Standard vLLM without speculative decoding
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to a local HuggingFace checkpoint directory}"
SERVED_NAME=${SERVED_NAME:-fast-rua-qwen27b}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18080}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-48}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
MAX_IMAGES=${MAX_IMAGES:-100}
TEMPERATURE=${TEMPERATURE:-0.0}
TOP_P=${TOP_P:-1.0}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-8192}
ENABLE_THINKING=${ENABLE_THINKING:-false}
SPEC_METHOD=${SPEC_METHOD:-dflash}             # dflash (default) | mtp | none
DRAFT_MODEL=${DRAFT_MODEL:-}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-}
PYTHON_BIN=${PYTHON_BIN:-python3}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

if [[ -z "${TP_SIZE:-}" ]]; then
  IFS=',' read -ra _DEVS <<< "$CUDA_VISIBLE_DEVICES"
  TP_SIZE=${#_DEVS[@]}
fi

EXTRA_ARGS=()
case "$SPEC_METHOD" in
  dflash)
    if [[ -z "$DRAFT_MODEL" ]]; then
      echo "Error: SPEC_METHOD=dflash requires DRAFT_MODEL=/path/to/Qwen3.8-27B-DFlash2." >&2
      echo "Download it with: huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2" >&2
      echo "Or switch to SPEC_METHOD=mtp (if checkpoint retains MTP weights) or SPEC_METHOD=none." >&2
      exit 1
    fi
    if [[ ! -d "$DRAFT_MODEL" ]]; then
      echo "Error: DRAFT_MODEL directory not found: $DRAFT_MODEL" >&2
      echo "Download it with: huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir \"$DRAFT_MODEL\"" >&2
      exit 1
    fi
    SPEC_TOKENS=${NUM_SPECULATIVE_TOKENS:-7}
    EXTRA_ARGS+=(
      --mamba-cache-mode align
      --block-size 128
      --safetensors-load-strategy prefetch
      --enable-prefix-caching
      --enable-chunked-prefill
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8,256,512,768,1024,1536,2048,3072,4096]}'
      --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":${SPEC_TOKENS},\"draft_sample_method\":\"probabilistic\",\"model\":\"${DRAFT_MODEL}\"}"
    )
    ;;
  mtp)
    SPEC_TOKENS=${NUM_SPECULATIVE_TOKENS:-3}
    # Preflight check: verify the target checkpoint actually contains MTP weights
    "$PYTHON_BIN" - "$MODEL_PATH" <<'PY'
import json, sys
from pathlib import Path

model_dir = Path(sys.argv[1])
idx_path = model_dir / "model.safetensors.index.json"
if idx_path.exists():
    wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    if not any("mtp" in k.lower() for k in wm):
        sys.exit(
            f"Error: SPEC_METHOD=mtp requested, but {model_dir} has no MTP weights in model.safetensors.index.json.\n"
            "Released Fast-RUA-27B-SFT/RL checkpoints do not ship MTP head weights; use SPEC_METHOD=dflash (default) or SPEC_METHOD=none."
        )
PY
    EXTRA_ARGS+=(
      --enable-prefix-caching
      --enable-chunked-prefill
      --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_TOKENS}}"
    )
    ;;
  none|"")
    ;;
  *)
    echo "Error: unknown SPEC_METHOD='$SPEC_METHOD' (expected: dflash | mtp | none)" >&2
    exit 1
    ;;
esac

exec "$PYTHON_BIN" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
    --skip-mm-profiling \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs "{\"enable_thinking\":${ENABLE_THINKING}}" \
    --generation-config vllm \
    --override-generation-config "{\"temperature\":${TEMPERATURE},\"top_p\":${TOP_P},\"max_new_tokens\":${MAX_NEW_TOKENS}}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
