#!/usr/bin/env bash
# Usage: bash launch.sh 0,1 [train.py options...]
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
root=$repo
if [[ $repo == */source && -d $repo/../models ]]; then
    root=$(dirname "$repo")
fi

if [[ ! ${1:-} =~ ^[0-9]+(,[0-9]+){0,3}$ ]]; then
    echo "Usage: bash launch.sh GPU_IDS [train.py options], e.g. 0,1 --resume" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=$1
shift
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
declare -A seen=()
for id in "${devices[@]}"; do
    if [[ -n ${seen[$id]:-} ]]; then
        echo "Repeated GPU: $id" >&2
        exit 2
    fi
    seen[$id]=1
done

python=${TRAIN_PYTHON:-$root/.venv/bin/python}
if [[ -z ${TRAIN_PYTHON:-} && ! -x $python ]]; then
    python=$repo/0_Fast-RUA/harness/.venvs/model-server/bin/python
fi
model=${MODEL_DIR:-$root/models/Qwen3.5-4B}
if [[ -z ${MODEL_DIR:-} && ! -d $model ]]; then
    model=$repo/1_models/Qwen3.5-4B
fi
data=${DATA_DIR:-$root/datasets/sft-10000}
if [[ -z ${DATA_DIR:-} && ! -d $data ]]; then
    shopt -s nullglob
    matches=("$repo"/output/sft-curriculum-*/data/train10000.jsonl)
    if (( ${#matches[@]} == 1 )); then
        data=$(dirname "${matches[0]}")
    fi
fi
train=$data/train10000.jsonl
if [[ ! -f $train ]]; then
    train=$data/train.jsonl
fi
if [[ ! -x $python || ! -f $model/config.json || ! -f $train || ! -f $data/val.jsonl ]]; then
    echo "Check TRAIN_PYTHON=$python MODEL_DIR=$model DATA_DIR=$data" >&2
    exit 2
fi
echo "GPUs=$CUDA_VISIBLE_DEVICES model=$model data=$data"
exec "$python" -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" \
    "$here/train.py" --train --model "$model" --train-jsonl "$train" \
    --val-jsonl "$data/val.jsonl" --image-root "$data" --expect-count 10000 \
    --output "$root/runs/qwen35-4b-lora-10000" "$@"
