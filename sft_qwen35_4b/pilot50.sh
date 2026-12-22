#!/usr/bin/env bash
# Local 50+10 pilot. With no arguments, check only, using the CPU.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
venvs="$here/../0_Fast-RUA/harness/.venvs"
python="$venvs/model-server/bin/python"
mode=${1---check}
case "$mode:$#" in
    --check:0|--check:1) export CUDA_VISIBLE_DEVICES="" ;;
    --train:1|--compare:2) export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" ;;
    *) echo "用法  bash sft_qwen35_4b/pilot50.sh [--check | --train | --compare RUN_DIR]" >&2
       exit 2 ;;
esac
if [[ $mode == --compare && ( ! -f "$2/metrics.json" || ! -f "$2/adapter/adapter_model.safetensors" ) ]]; then
    echo "请提供 PILOT50_OK 后面的完整运行目录" >&2
    exit 2
fi

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$here/.smoke-deps"
CUDA_VISIBLE_DEVICES="" "$venvs/robodojo-policy/bin/python" -IB "$here/build_pilot50.py" --check
if [[ $mode == --compare ]]; then
    exec "$python" -Bsu "$here/compare_current_adapter.py" --pilot50 \
        --adapter "$2/adapter" --output "$2/paired-tools.json"
fi
if [[ $mode == --check ]]; then
    "$python" -Bs -c 'import peft, torch, transformers; print("PEFT", peft.__version__, "Torch", torch.__version__, "Transformers", transformers.__version__)'
fi
exec "$python" -Bsu "$here/current_tools/run.py" --pilot50 "$mode"
