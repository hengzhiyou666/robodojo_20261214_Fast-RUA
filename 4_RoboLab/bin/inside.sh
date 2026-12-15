#!/bin/bash
set -euo pipefail
export HOME="$PWD/cache/home" XDG_CONFIG_HOME="$PWD/cache/xdg/config" XDG_DATA_HOME="$PWD/cache/xdg/data" XDG_STATE_HOME="$PWD/cache/xdg/state" XDG_CACHE_HOME="$PWD/cache/xdg/cache"
export CUDA_CACHE_PATH="$PWD/cache/cuda" WARP_CACHE_DIR="$PWD/cache/warp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export ROBOLAB_FAST_RUA_ROOT="$PWD/../0_Fast-RUA" ROBOLAB_RENDER_GPU=0 CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMNI_CONFIG_PATH="$PWD/robolab_runtime/omni_config" PRIVACY_CONSENT=N PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" NO_PROXY="localhost,127.0.0.1" no_proxy="localhost,127.0.0.1" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
if [ "$1" = episode ]; then
    shift
    exec /usr/bin/python3 -Bu bin/episode120.py "$@"
fi
if [ "$1" = check ]; then
    export PYTHONPATH="$ROBOLAB_FAST_RUA_ROOT/harness/src:$ROBOLAB_FAST_RUA_ROOT/src"
    P="$PWD"
    cd "$P/tmp/kit-check"
    exec "$P/envs/robolab/bin/python" -Bu "$P/bin/kit-check.py" > "$P/logs/kit-check.log" 2>&1
fi
exec /usr/bin/python3 -Bu bin/run-two.py "$@" >> logs/test.log 2>&1
