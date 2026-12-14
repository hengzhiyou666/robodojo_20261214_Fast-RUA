#!/usr/bin/env bash
# Fast-RUA Qwen3.8-27B Supervised Fine-Tuning (SFT) with 50:50 VQA Co-Training.
#
# Required environment variables:
#   MODEL_PATH    Path to local HuggingFace Qwen3.8-27B checkpoint
#   DATA_DIR      Directory containing train.jsonl, val.jsonl, and train.index.jsonl
#   OUTPUT_DIR    Directory for checkpoints and metrics
#
# Optional environment variables:
#   CONFIG                  YAML config file (default: sft/configs/qwen3_8_27b.yaml)
#   TEACHER_DATA            Filtered VQA teacher snapshot (answers.jsonl + answers.index + source.json)
#   TRAIN_LENGTH_INDEX      Path to train.index.jsonl (default: $DATA_DIR/train.index.jsonl)
#   DS_CONFIG               DeepSpeed config override (default from CONFIG)
#   NNODES                  Number of nodes (default: ${WORLD_SIZE:-1})
#   NODE_RANK               Zero-based node index (default: ${RANK:-0})
#   NPROC_PER_NODE          GPUs per node (default from CONFIG: 8)
#   MASTER_ADDR             Head node address (default: 127.0.0.1)
#   MASTER_PORT             Rendezvous port (default: 29500)
#   GRAD_ACCUM              Gradient accumulation steps override (default from CONFIG: 2)
#   EPOCHS                  Number of epochs override (default from CONFIG: 2)
#   LR                      Learning rate override (default from CONFIG: 1e-5)
#   MAX_LENGTH              Max sequence length override (default from CONFIG: 139264)
#   TEACHER_SAMPLE_PERCENT  VQA teacher share per update override (default from CONFIG: 50)
#   PYTHON_BIN              Python executable with transformers/deepspeed/torch (default: python3)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
SFT_DIR=$(cd "$SCRIPT_DIR/.." && pwd -P)
ROOT_DIR=$(cd "$SFT_DIR/.." && pwd -P)

: "${MODEL_PATH:?Set MODEL_PATH to a local Qwen3.8-27B checkpoint directory}"
: "${DATA_DIR:?Set DATA_DIR to the prepared action SFT dataset directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the training output directory}"

PYTHON_BIN=${PYTHON_BIN:-python3}
CONFIG=${CONFIG:-$SFT_DIR/configs/qwen3_8_27b.yaml}
[[ -f "$CONFIG" ]] || { echo "Missing SFT YAML config: $CONFIG" >&2; exit 1; }
CONFIG_DIR=$(cd "$(dirname "$CONFIG")" && pwd -P)

_cfg() { "$PYTHON_BIN" "$ROOT_DIR/scripts/_read_yaml.py" "$CONFIG" "$1" "${2:-}"; }

_ds_default=$(_cfg deepspeed zero2_qwen27b.json)
if [[ "$_ds_default" != /* ]]; then
    _ds_default="$CONFIG_DIR/$_ds_default"
fi
DS_CONFIG=${DS_CONFIG:-$_ds_default}
LENGTH_INDEX=${TRAIN_LENGTH_INDEX:-$DATA_DIR/train.index.jsonl}
NNODES=${NNODES:-${WORLD_SIZE:-1}}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
NPROC_PER_NODE=${NPROC_PER_NODE:-$(_cfg nproc_per_node 8)}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
GRAD_ACCUM=${GRAD_ACCUM:-$(_cfg gradient_accumulation_steps 2)}
EPOCHS=${EPOCHS:-$(_cfg epochs 2)}
LR=${LR:-$(_cfg lr 1e-5)}
MAX_LENGTH=${MAX_LENGTH:-$(_cfg max_length 139264)}
TEACHER_SAMPLE_PERCENT=${TEACHER_SAMPLE_PERCENT:-$(_cfg teacher_sample_percent 50)}

[[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
    echo "Missing train.jsonl or val.jsonl in DATA_DIR=$DATA_DIR" >&2
    exit 1
}

export PYTHONPATH="$SFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

cmd=(
    "$SFT_DIR/train.py"
    --config "$CONFIG"
    --model "$MODEL_PATH"
    --data "$DATA_DIR"
    --output "$OUTPUT_DIR"
    --deepspeed "$DS_CONFIG"
    --max-length "$MAX_LENGTH"
    --gradient-accumulation-steps "$GRAD_ACCUM"
    --epochs "$EPOCHS"
    --lr "$LR"
)

if [[ -s "$LENGTH_INDEX" ]]; then
    cmd+=(--train-length-index "$LENGTH_INDEX")
fi

if [[ -n "${TEACHER_DATA:-}" ]]; then
    cmd+=(--onevision "$TEACHER_DATA" --teacher-sample-percent "$TEACHER_SAMPLE_PERCENT")
fi

cmd+=("$@")

for arg in "$@"; do
    if [[ "$arg" == --check-data ]]; then
        exec "$PYTHON_BIN" "${cmd[@]}"
    fi
done

mkdir -p "$OUTPUT_DIR"
exec "$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "${cmd[@]}"
