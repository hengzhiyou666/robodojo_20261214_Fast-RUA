#!/usr/bin/env bash
# Copied to runtime/activate.sh by setup_sim.sh. Source in the simulator shell.
_rbdj_runtime_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$_rbdj_runtime_dir/.venv-isaac/bin/activate"
# Keep the benchmark paths provided by XPolicyLab and remove incompatible ROS and CUDA 11 libraries.
_rbdj_clean_runtime_paths() {
    local key=$1 entry
    local -a paths=() clean_paths=()
    local IFS=:
    read -r -a paths <<<"${!key-}"
    for entry in "${paths[@]}"; do
        case "$entry" in
            ""|/opt/ros/*|*/install/*/local/lib/python*/dist-packages|/usr/local/cuda-11.*) continue ;;
            /usr/local/cuda/*) [[ $(readlink -f /usr/local/cuda) != /usr/local/cuda-11.* ]] || continue ;;
        esac
        clean_paths+=("$entry")
    done
    if (( ${#clean_paths[@]} )); then
        export "$key=${clean_paths[*]}"
    else
        unset "$key"
    fi
}
_rbdj_clean_runtime_paths LD_LIBRARY_PATH
_rbdj_clean_runtime_paths PYTHONPATH
for _rbdj_key in CUDA_HOME CUDA_PATH CUDA_ROOT; do
    if [[ -n "${!_rbdj_key-}" && "$(readlink -f "${!_rbdj_key}")" == /usr/local/cuda-11.* ]]; then
        unset "$_rbdj_key"
    fi
done
unset _rbdj_key
unset -f _rbdj_clean_runtime_paths
export XDG_CACHE_HOME="$_rbdj_runtime_dir/xdg/cache"
export XDG_CONFIG_HOME="$_rbdj_runtime_dir/xdg/config"
export XDG_DATA_HOME="$_rbdj_runtime_dir/xdg/data"
export XDG_STATE_HOME="$_rbdj_runtime_dir/xdg/state"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/python"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export WARP_CACHE_DIR="$XDG_CACHE_HOME/warp"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CONFIG_HOME/matplotlib"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$_rbdj_runtime_dir/uv-cache"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
unset _rbdj_runtime_dir
