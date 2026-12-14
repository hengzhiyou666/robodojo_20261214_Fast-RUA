#!/usr/bin/env bash
# Multi-node DeepSpeed ZeRO-2 SFT launcher for Qwen3.5-4B / Qwen3.5-9B model-scaling ablations.
# Keeps global_batch=64, 50:50 VQA co-training, lr=1e-5, epochs=2, max_length=139264.
#
# Examples:
#   # Qwen3.5-4B on 2x8 GPUs (micro_batch=4, ga=1, gbs=64)
#   MODEL_PATH=/path/to/Qwen3.5-4B DATA_DIR=/path/to/action-sft TEACHER_DATA=/path/to/vqa \
#   OUTPUT_DIR=./runs/qwen35-4b-sft NNODES=2 NODE_RANK=0 MASTER_ADDR=<ip> \
#     bash sft/scripts/run_sft_qwen35.sh 4B
#
#   # Qwen3.5-9B on 4x8 GPUs (micro_batch=2, ga=1, gbs=64)
#   MODEL_PATH=/path/to/Qwen3.5-9B DATA_DIR=/path/to/action-sft TEACHER_DATA=/path/to/vqa \
#   OUTPUT_DIR=./runs/qwen35-9b-sft NNODES=4 NODE_RANK=0 MASTER_ADDR=<ip> \
#     bash sft/scripts/run_sft_qwen35.sh 9B
#
#   # Dry-run config or data check (no GPU required)
#   bash sft/scripts/run_sft_qwen35.sh 9B --print-config
#   bash sft/scripts/run_sft_qwen35.sh 4B --check-data
set -euo pipefail

SIZE=${1:?usage: run_sft_qwen35.sh 4B|9B [--check-data|--print-config]}
shift
case "$SIZE" in
    4B|9B) ;;
    *) echo "Error: model size must be 4B or 9B (got: $SIZE)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SFT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$SFT_DIR/.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to local Qwen3.5-4B or Qwen3.5-9B weights}"
: "${DATA_DIR:?Set DATA_DIR to action SFT dataset directory (containing train.jsonl, val.jsonl)}"
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/runs/fast-rua-qwen35-${SIZE}-sft"}
REFERENCE_PROCESSOR=${REFERENCE_PROCESSOR:-"$MODEL_PATH"}
TEACHER_DATA=${TEACHER_DATA:-}
TRAIN_INDEX=${TRAIN_INDEX:-"$DATA_DIR/train.index.jsonl"}
PYTHON_BIN=${PYTHON_BIN:-python3}

SIZE_LOWER=$(printf '%s' "$SIZE" | tr '[:upper:]' '[:lower:]')
CONFIG=${CONFIG:-"$SFT_DIR/configs/qwen3_5_${SIZE_LOWER}.yaml"}
[[ -f "$CONFIG" ]] || { echo "Missing SFT YAML config: $CONFIG" >&2; exit 1; }
CONFIG_DIR=$(cd "$(dirname "$CONFIG")" && pwd -P)

_cfg() { "$PYTHON_BIN" "$ROOT_DIR/scripts/_read_yaml.py" "$CONFIG" "$1" "${2:-}"; }

_ds_default=$(_cfg deepspeed zero2_qwen27b.json)
if [[ "$_ds_default" != /* ]]; then
    _ds_default="$CONFIG_DIR/$_ds_default"
fi
DEEPSPEED_CFG=${DEEPSPEED_CFG:-"$_ds_default"}

_user_nnodes=${NNODES:-}
_user_mb=${MICRO_BATCH:-}
_yaml_nnodes=$(_cfg nnodes "$([[ "$SIZE" == "9B" ]] && echo 4 || echo 2)")
_yaml_mb=$(_cfg micro_batch "$((8 / _yaml_nnodes))")

NNODES=${NNODES:-$_yaml_nnodes}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(_cfg nproc_per_node 8)}
if [[ -n "$_user_mb" ]]; then
    MICRO_BATCH=$_user_mb
elif [[ -n "$_user_nnodes" && "$_user_nnodes" != "$_yaml_nnodes" && "$NNODES" -ge 2 && "$NNODES" -le 8 && $((8 % NNODES)) -eq 0 ]]; then
    # Preserve historical NNODES scaling (2 -> mb=4, 4 -> mb=2, 8 -> mb=1) when caller overrides NNODES without MICRO_BATCH
    MICRO_BATCH=$((8 / NNODES))
else
    MICRO_BATCH=$_yaml_mb
fi
GLOBAL_BATCH=${GLOBAL_BATCH:-$(_cfg global_batch_size 64)}
EPOCHS=${EPOCHS:-$(_cfg epochs 2)}
LR=${LR:-$(_cfg lr 1e-5)}
MAX_LENGTH=${MAX_LENGTH:-$(_cfg max_length 139264)}
TEACHER_PERCENT=${TEACHER_PERCENT:-$(_cfg teacher_sample_percent 50)}

BATCH_PER_FORWARD=$((NNODES * NPROC_PER_NODE * MICRO_BATCH))
if (( BATCH_PER_FORWARD > GLOBAL_BATCH || GLOBAL_BATCH % BATCH_PER_FORWARD != 0 )); then
    echo "Error: NNODES*NPROC_PER_NODE*MICRO_BATCH ($BATCH_PER_FORWARD) must divide GLOBAL_BATCH ($GLOBAL_BATCH)" >&2
    exit 2
fi
GRAD_ACCUM=$((GLOBAL_BATCH / BATCH_PER_FORWARD))

export PYTHONPATH="$SFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export DS_SKIP_CUDA_CHECK=1

ARGS=(
    "$SFT_DIR/train.py"
    --config "$CONFIG"
    --model "$MODEL_PATH"
    --reference-processor "$REFERENCE_PROCESSOR"
    --data "$DATA_DIR"
    --deepspeed "$DEEPSPEED_CFG"
    --output "$OUTPUT_DIR"
    --micro-batch "$MICRO_BATCH"
    --gradient-accumulation-steps "$GRAD_ACCUM"
    --max-length "$MAX_LENGTH"
    --epochs "$EPOCHS"
    --lr "$LR"
    --teacher-sample-percent "$TEACHER_PERCENT"
)
if [[ -f "$TRAIN_INDEX" ]]; then
    ARGS+=(--train-length-index "$TRAIN_INDEX")
fi
if [[ -n "$TEACHER_DATA" ]]; then
    ARGS+=(--onevision "$TEACHER_DATA")
fi

if [[ "${1:-}" == "--print-config" ]]; then
    printf 'size=%s\nmodel=%s\nreference_processor=%s\nnodes=%s\ngpus_per_node=%s\nmicro_batch=%s\ngradient_accumulation=%s\nglobal_batch=%s\noutput=%s\n' \
        "$SIZE" "$MODEL_PATH" "$REFERENCE_PROCESSOR" "$NNODES" "$NPROC_PER_NODE" "$MICRO_BATCH" "$GRAD_ACCUM" "$GLOBAL_BATCH" "$OUTPUT_DIR"
    exit 0
fi
if [[ "${1:-}" == "--check-data" ]]; then
    exec "$PYTHON_BIN" "${ARGS[@]}" --check-data
fi

NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
DEFAULT_PORT=$([[ "$SIZE" == "9B" ]] && echo 29595 || echo 29545)
MASTER_PORT=${MASTER_PORT:-$DEFAULT_PORT}

mkdir -p "$OUTPUT_DIR"
exec "$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "${ARGS[@]}" \
    "$@"
