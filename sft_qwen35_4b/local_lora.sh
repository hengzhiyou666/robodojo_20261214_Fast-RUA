#!/usr/bin/env bash
# Offline local check, small LoRA run, or paired decisions on synthetic samples.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
venvs="$here/../0_Fast-RUA/harness/.venvs"
python="$venvs/model-server/bin/python"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$here/.smoke-deps"

case "${1:---check}" in
    --check|--smoke) [[ $# -le 1 ]] || exit 2 ;;
    --compare) [[ $# -eq 2 && -f "$2/adapter/adapter_config.json" ]] || {
        echo "Expected a local run directory containing adapter/" >&2
        exit 2
    } ;;
    *) echo "Usage: bash local_lora.sh [--check | --smoke | --compare RUN_DIR]" >&2
       exit 2 ;;
esac

"$venvs/robodojo-policy/bin/python" -IB "$here/build_current_tools.py" --check
"$python" -Bs -c 'import peft, torch, transformers; print("PEFT", peft.__version__, "Torch", torch.__version__, "Transformers", transformers.__version__)'
case "${1:---check}" in
    --check) exec "$python" -IB "$here/current_tools/run.py" --check ;;
    --smoke) exec "$python" -Bsu "$here/current_tools/run.py" --train ;;
    --compare) exec "$python" -Bsu "$here/compare_current_adapter.py" \
        --adapter "$2/adapter" --output "$2/paired-tools.json" ;;
esac
