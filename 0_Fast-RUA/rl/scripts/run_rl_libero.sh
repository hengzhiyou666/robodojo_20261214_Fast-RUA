#!/usr/bin/env bash
# Fast-RUA Online GRPO Reinforcement Learning across all four LIBERO suites
# (Spatial, Object, Goal, Long / libero_10) with the 3D Perception & Control Harness.
#
# Configuration is driven by YAML recipes under rl/configs/ (plus hardware presets
# in rl/configs/hardware/{b200,h100,gb300}.yaml):
#   - rl/configs/libero_qwen27b.yaml         (default; standard LIBERO Panda + native 512x512 cameras)
#   - rl/configs/libero_robotiq_qwen27b.yaml (mixed Panda / Robotiq 2F-85 + calibrated FR3 1280x720 cameras)
#
# Override via CONFIG=/path/to/custom.yaml, environment variables (e.g. GPU=h100 BATCH=64),
# or trailing Hydra overrides on the command line.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
source "$ROOT/rl/scripts/env_paths.sh"

_pick_yaml_python() {
  local cands=()
  [[ -n "${YAML_PYTHON:-}" ]] && cands+=("$YAML_PYTHON")
  [[ -n "${VERL_ENV:-}" ]] && cands+=("$VERL_ENV/bin/python")
  [[ -n "${WORK_DIR:-}" ]] && cands+=("$WORK_DIR/envs/verl/bin/python")
  [[ -n "${RUA_HARNESS_PYTHON:-}" ]] && cands+=("$RUA_HARNESS_PYTHON")
  cands+=(python3)
  local cand
  for cand in "${cands[@]}"; do
    if [[ "$cand" == "python3" ]]; then
      if command -v python3 >/dev/null 2>&1 && python3 -c "import yaml" >/dev/null 2>&1; then
        echo python3; return 0
      fi
    elif [[ -x "$cand" ]] && "$cand" -c "import yaml" >/dev/null 2>&1; then
      echo "$cand"; return 0
    fi
  done
  for cand in "${cands[@]}"; do
    if [[ "$cand" == "python3" ]]; then
      command -v python3 >/dev/null 2>&1 && { echo python3; return 0; }
    elif [[ -x "$cand" ]]; then
      echo "$cand"; return 0
    fi
  done
  echo python3
}
_YAML_PY=$(_pick_yaml_python)
export YAML_PYTHON="${YAML_PYTHON:-$_YAML_PY}"

if [[ -n "${CONFIG:-}" ]]; then
  [[ -f "$CONFIG" ]] || { echo "Missing RL YAML config: $CONFIG" >&2; exit 1; }
  _cfg_bench=$("$_YAML_PY" "$ROOT/scripts/_read_yaml.py" "$CONFIG" bench libero)
  export RUA_HARNESS_BENCH=${RUA_HARNESS_BENCH:-$_cfg_bench}
else
  _bench=${RUA_HARNESS_BENCH:-libero}
  CONFIG=$ROOT/rl/configs/${_bench}_qwen27b.yaml
  [[ -f "$CONFIG" ]] || { echo "Missing RL YAML config for RUA_HARNESS_BENCH=$_bench: $CONFIG" >&2; exit 1; }
fi

_rl_cfg() { "$_YAML_PY" "$ROOT/scripts/_read_yaml.py" "$CONFIG" "$1" "${2:-}"; }
_resolve_repo_path() {
  local p=$1
  if [[ -n "$p" && "$p" != /* ]]; then
    echo "$ROOT/$p"
  else
    echo "$p"
  fi
}

source "$ROOT/rl/scripts/libero_profile.sh"

_model_recipe_default=$(_resolve_repo_path "$(_rl_cfg model_recipe rl/models/qwen3_8_27b.sh)")
export MODEL_FILE=${MODEL_FILE:-$_model_recipe_default}
export GPU=${GPU:-$(_rl_cfg hardware b200)}
export RUN=${RUN:-$ROOT/runs/rl_${RUA_HARNESS_BENCH:-libero}_$(date -u +%Y%m%dT%H%M%SZ)}
export TRAINER_NNODES=${TRAINER_NNODES:-$(_rl_cfg cluster.trainer_nnodes 2)}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-$(_rl_cfg cluster.rollout_nnodes 3)}
export BATCH=${BATCH:-$(_rl_cfg data.train_batch_size 128)}
export N=${N:-$(_rl_cfg rollout.n 8)}
export MAX_PROMPT=${MAX_PROMPT:-$(_rl_cfg data.max_prompt_length 16384)}
export MAX_RESPONSE=${MAX_RESPONSE:-$(_rl_cfg data.max_response_length 160000)}
export STEPS=${STEPS:-$(_rl_cfg trainer.total_training_steps 1000)}
export EPOCHS=${EPOCHS:-$(_rl_cfg trainer.total_epochs 100)}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-$(_rl_cfg rollout.sessions_per_replica 64)}
export LOGGER=${LOGGER:-$(_rl_cfg trainer.logger '["console","file","tensorboard"]')}

_servers_per_node=${LIBERO_SERVERS_PER_NODE:-$(_rl_cfg cluster.libero_servers_per_node 32)}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-$((ROLLOUT_NNODES * _servers_per_node))}
export INITIAL_STATE_SAMPLING=${INITIAL_STATE_SAMPLING:-$(_rl_cfg trainer.initial_state_sampling.enable true)}

default_episodes=$(_resolve_repo_path "$(_rl_cfg data.train_files)")
default_val=$(_resolve_repo_path "$(_rl_cfg data.val_files)")
default_tool=$(_resolve_repo_path "$(_rl_cfg data.tool_config)")

export EPISODES=${EPISODES:-$default_episodes}
export VAL_EPISODES=${VAL_EPISODES:-$default_val}
export TOOL_CONFIG=${TOOL_CONFIG:-$default_tool}
export EXTRA_MODULES=fast_rua.envs.rua_harness.tool_parser

: "${RUA_HARNESS_PYTHON:?Set RUA_HARNESS_PYTHON to a Python environment with harness dependencies}"
if [[ $RUA_HARNESS_LIBERO_CAMERA_CONFIG != native ]]; then
  read -r IMAGE_WIDTH IMAGE_HEIGHT < <("$RUA_HARNESS_PYTHON" -c \
    'import json,sys; c=json.load(open(sys.argv[1]))["cameras"]; print(max(x["image_size"][0] for x in c), max(x["image_size"][1] for x in c))' \
    "$RUA_HARNESS_LIBERO_CAMERA_CONFIG")
  export IMAGE_WIDTH IMAGE_HEIGHT
fi

export RUA_HARNESS_SAM3_URL=${RUA_HARNESS_SAM3_URL:-http://127.0.0.1:${SAM3_PORT:-18300}}
_agent_loop=$(_rl_cfg rollout.agent_loop rua_harness_native)
_multi_turn_fmt=$(_rl_cfg rollout.multi_turn_format rua_harness_native)
_rollout_mem=${ROLLOUT_GPU_MEMORY_UTILIZATION:-$(_rl_cfg rollout.standalone_gpu_memory_utilization 0.80)}
_enable_thinking=$(_rl_cfg data.enable_thinking false)
_skip_prob=${INITIAL_STATE_SKIP_PROB:-$(_rl_cfg trainer.initial_state_sampling.skip_probability 0.8)}
_rec_groups=${INITIAL_STATE_RECOVERY_GROUPS:-$(_rl_cfg trainer.initial_state_sampling.recovery_groups 1)}
_rec_min_fail=${INITIAL_STATE_RECOVERY_MIN_FAILURES:-$(_rl_cfg trainer.initial_state_sampling.recovery_min_failures 2)}

ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
ARGS=(
  "actor_rollout_ref.rollout.agent.default_agent_loop=${_agent_loop}"
  "actor_rollout_ref.rollout.multi_turn.format=${_multi_turn_fmt}"
  "actor_rollout_ref.rollout.standalone_gpu_memory_utilization=${_rollout_mem}"
  '~data.apply_chat_template_kwargs.reasoning_effort'
  "++data.apply_chat_template_kwargs.enable_thinking=${_enable_thinking}"
  "trainer.v1.sampler.initial_state_sampling.enable=${INITIAL_STATE_SAMPLING}"
  "trainer.v1.sampler.initial_state_sampling.skip_probability=${_skip_prob}"
  "trainer.v1.sampler.initial_state_sampling.recovery_groups=${_rec_groups}"
  "trainer.v1.sampler.initial_state_sampling.recovery_min_failures=${_rec_min_fail}"
)
for name in RUA_HARNESS_ROOT RUA_HARNESS_PYTHON RUA_HARNESS_LIBERO_PYTHON RUA_HARNESS_LIBERO_ENV RUA_HARNESS_HOST_LIB \
            RUA_HARNESS_SERVER_N RUA_HARNESS_SAM3_URL RUA_HARNESS_LIBERO_ROBOT RUA_HARNESS_LIBERO_CAMERA_CONFIG \
            RUA_HARNESS_LIBERO_CAMERA_VIEW RUA_HARNESS_LIBERO_CAMERA_SEED; do
  ARGS+=("$ENV_VAR.$name='${!name}'")
done
if [[ ${RUA_HARNESS_BENCH:-libero} == libero_robotiq ]]; then
  for name in RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_CONFIG RUA_HARNESS_LIBERO_ROBOTIQ_CAMERA_VIEW RUA_HARNESS_LIBERO_ROBOTIQ_SEED; do
    ARGS+=("$ENV_VAR.$name='${!name}'")
  done
fi

_hydra_overrides=$("$_YAML_PY" "$ROOT/scripts/_read_yaml.py" "$CONFIG" --list hydra_overrides)
if [[ -n "$_hydra_overrides" ]]; then
  while IFS= read -r _ov; do
    [[ -n "$_ov" ]] && ARGS+=("$_ov")
  done <<< "$_hydra_overrides"
fi

exec bash "$ROOT/rl/scripts/_launch_grpo.sh" "${ARGS[@]}" "$@"
