#!/usr/bin/env bash
set -euo pipefail
runner=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$HOME/qwen35_sft_smoke"
export CUDA_VISIBLE_DEVICES="${SMOKE_GPU:-1}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "Run directory: $runner"
echo "Physical GPU: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv
data="$PWD/Qwen3.5-4B"
"$PWD/.venv/bin/python" - "$data" <<'PY'
from pathlib import Path
import json
import sys
from safetensors import safe_open
d = Path(sys.argv[1])
index = json.loads((d/'model.safetensors.index.json').read_text())["weight_map"]
for name in sorted(set(index.values())):
    with safe_open(d/name, framework="pt", device="cpu") as f:
        if set(f.keys()) != {k for k,p in index.items() if p==name}:
            raise ValueError(f"Unexpected weight keys: {name}")
    print("SHARD_OK",name,(d/name).stat().st_size)
PY
"$PWD/.venv/bin/python" "$runner/run.py" --model "$data" --train 2>&1 | tee "$runner/log-$(date +%Y%m%d-%H%M%S).txt"
