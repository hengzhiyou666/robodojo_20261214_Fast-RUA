#!/usr/bin/env bash
# This file is also sourced by Fast-RUA's harness/scripts/run_one.sh.
_project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
_venvs="$_project/0_Fast-RUA/harness/.venvs"
export RUA_HARNESS_ENV="$_project/scripts/env.sh"
export ROBODOJO_ROOT="$_project/3_benchmark/RoboDojo"
export FAST_RUA_ISAAC_RUNTIME="$_project/runtime"
export EVAL_ENV="$FAST_RUA_ISAAC_RUNTIME/.venv-isaac"
export POLICY_ENV="$_venvs/robodojo-policy"
export RUA_HARNESS_PYTHON="$POLICY_ENV/bin/python"
export SAM3_PYTHON="$_venvs/sam3/bin/python"
export SAM3_CHECKPOINT_PATH="$_project/0_Fast-RUA/harness/checkpoints/sam3.pt"
export MODEL_PATH="${MODEL_PATH:-$_project/1_models/Fast-RUA-4B-SFT}"
export RUA_HARNESS_MODEL="$MODEL_PATH"
export RUA_HARNESS_API_BASE="http://127.0.0.1:${MODEL_PORT:-18080}/v1"
export RUA_HARNESS_SAM3_URL="http://127.0.0.1:${SAM3_PORT:-18300}"
export RUA_HARNESS_API=openai RUA_HARNESS_API_KEY_FILE='' OPENAI_API_KEY=local-eval
export RUA_HARNESS_STREAM=false RUA_HARNESS_RESPONSES=false RUA_HARNESS_REASONING_EFFORT="${RUA_HARNESS_REASONING_EFFORT:-}"
export RUA_HARNESS_SCRIPT='' EVAL_ENV_TYPE=sim PYTHONNOUSERSITE=1 PRIVACY_CONSENT=N
# Machine-local offline assets for the managed wrist pipeline. An explicit
# environment value takes priority, including an empty string to disable it.
if [[ ${RUA_HARNESS_MANAGED_CONTEXT:-0} == 1 && ! -v RUA_GRASPGENX_ROOT && -s "$_project/runtime/graspgenx-root.txt" ]]; then
    RUA_GRASPGENX_ROOT=$(<"$_project/runtime/graspgenx-root.txt")
    export RUA_GRASPGENX_ROOT
fi
export ROBODOJO_MAX_BASH_RETRIES=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PATH="$_project/scripts/venv-bridge/bin:$PATH"
unset _project _venvs
