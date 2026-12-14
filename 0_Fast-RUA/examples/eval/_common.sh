#!/usr/bin/env bash
# Shared Mode-A (one-click auto-serve) / Mode-B (connect to existing server) helper
# sourced by examples/eval/eval_*.sh scripts.
#
# GPU allocation (automatic separation between server and client when multiple GPUs exist):
#   - VLLM_GPUS : GPUs for vLLM inference server (default: "0,1" if >=2 GPUs, else "0")
#   - SIM_GPUS  : GPUs for simulator client workers (default: all GPUs NOT in VLLM_GPUS; falls back to "0")
#   - EGL       : Single-episode simulator render GPU (default: first GPU in SIM_GPUS)
#   - SAM3_GPU  : GPU for SAM3 perception service (default: first GPU in SIM_GPUS)
#   - GPU_MEM_UTIL: Automatically lowered to 0.65 if SAM3/sim shares a GPU with vLLM, else 0.85.
#
# Mode A (Default when MODEL_PATH is set):
#   Automatically starts SAM3 (if SAM3_CHECKPOINT_PATH is set and port is not yet up),
#   vLLM (serving/serve_vllm.sh, SPEC_METHOD=dflash by default, or mtp / none), and
#   serving/local_gateway.py, waits for readiness, and cleans them up on exit.
#
# Mode B (When MODEL_PATH is unset):
#   Connects directly to an already-running API_BASE (local or remote via SSH tunnel).

_EVAL_SERVER_PIDS=()

load_harness_env() {
  # Load machine environment settings ($RUA_HARNESS_ENV or harness/config/env.sh)
  # before selecting PYTHON or starting backend services, so single and batch modes
  # resolve simulator Pythons, env files, and SAM3 checkpoints identically.
  local harness_dir=${1:-${HARNESS:-$ROOT/harness}}
  local explicit_env=${RUA_HARNESS_ENV:-}
  local env_file=${explicit_env:-$harness_dir/config/env.sh}

  if [[ -n "$explicit_env" && ! -f "$env_file" ]]; then
    echo "[eval] RUA_HARNESS_ENV file not found: $env_file" >&2
    return 1
  fi
  # Preserve explicit caller CLI overrides so unconditional `export VAR=...` lines
  # in env.sh fill defaults without overwriting caller-supplied values.
  local _preserve_vars=(
    WORK_DIR RUA_HARNESS_PYTHON PYTHON_BIN
    RUA_HARNESS_LIBERO_PYTHON RUA_HARNESS_LIBERO_ENV
    RUA_HARNESS_ROBOLAB_PYTHON RUA_HARNESS_ROBOLAB_ENV
    RUA_HARNESS_ROBOCASA_PYTHON RUA_HARNESS_ROBOCASA_ENV RUA_HARNESS_ROBOCASA_SPLIT
    RUA_HARNESS_ROBOTWIN_PYTHON RUA_HARNESS_ROBOTWIN_ENV
    SAM3_PYTHON SAM3_CHECKPOINT_PATH SAM3_URL
    ROBODOJO_ROOT POLICY_ENV EVAL_ENV
    API_BASE MODEL MODEL_PATH DRAFT_MODEL OPENAI_API_KEY
  )
  local _var _saved_names=() _saved_vals=()
  for _var in "${_preserve_vars[@]}"; do
    if [[ -n "${!_var:-}" ]]; then
      _saved_names+=("$_var")
      _saved_vals+=("${!_var}")
    fi
  done

  if [[ -f "$env_file" ]]; then
    # shellcheck disable=SC1090
    source "$env_file"

    local _i
    for (( _i = 0; _i < ${#_saved_names[@]}; _i++ )); do
      printf -v "${_saved_names[$_i]}" '%s' "${_saved_vals[$_i]}"
      export "${_saved_names[$_i]}"
    done
    export _RUA_HARNESS_ENV_LOADED="$env_file"
  fi

  _detect_default_eval_paths "$harness_dir"
}

_detect_default_eval_paths() {
  # Auto-detect standard simulator & serving Python paths installed by:
  #   - harness/scripts/setup/setup_{libero,robocasa,robotwin}.sh  (harness/.venvs/bench-*)
  #   - WORK_DIR=... bash scripts/install.sh <target>              ($WORK_DIR/envs/*)
  # Priority: explicit CLI env vars > harness/config/env.sh > auto-detected defaults.
  local harness_dir=$1
  local root_dir=${ROOT:-$(cd "$harness_dir/.." && pwd -P)}
  local work_dirs=()
  [[ -n "${WORK_DIR:-}" ]] && work_dirs+=("$WORK_DIR")
  [[ -d "$root_dir/work" && "${WORK_DIR:-}" != "$root_dir/work" ]] && work_dirs+=("$root_dir/work")

  # LIBERO / LIBERO-PRO
  if [[ -z "${RUA_HARNESS_LIBERO_PYTHON:-}" ]]; then
    if [[ -x "$harness_dir/.venvs/bench-libero/bin/python" ]]; then
      export RUA_HARNESS_LIBERO_PYTHON="$harness_dir/.venvs/bench-libero/bin/python"
    else
      local wd
      for wd in ${work_dirs[@]+"${work_dirs[@]}"}; do
        if [[ -x "$wd/envs/libero/bin/python" ]]; then
          export RUA_HARNESS_LIBERO_PYTHON="$wd/envs/libero/bin/python"
          break
        fi
      done
    fi
  fi
  if [[ -z "${RUA_HARNESS_LIBERO_ENV:-}" && "${RUA_HARNESS_LIBERO_PYTHON:-}" == "$harness_dir/.venvs/bench-libero/"* && -f "$harness_dir/.bench-data/libero-pro/env.sh" ]]; then
    export RUA_HARNESS_LIBERO_ENV="$harness_dir/.bench-data/libero-pro/env.sh"
  fi

  # RoboLab (Isaac Sim / Isaac Lab)
  if [[ -z "${RUA_HARNESS_ROBOLAB_PYTHON:-}" ]]; then
    local wd
    for wd in ${work_dirs[@]+"${work_dirs[@]}"}; do
      if [[ -x "$wd/envs/robolab/bin/python" ]]; then
        export RUA_HARNESS_ROBOLAB_PYTHON="$wd/envs/robolab/bin/python"
        break
      fi
    done
    if [[ -z "${RUA_HARNESS_ROBOLAB_PYTHON:-}" && -x "$harness_dir/.venvs/bench-robolab/bin/python" ]]; then
      export RUA_HARNESS_ROBOLAB_PYTHON="$harness_dir/.venvs/bench-robolab/bin/python"
    fi
  fi
  if [[ -z "${RUA_HARNESS_ROBOLAB_ENV:-}" && "${RUA_HARNESS_ROBOLAB_PYTHON:-}" == "$harness_dir/.venvs/bench-robolab/"* && -f "$harness_dir/.bench-data/robolab/env.sh" ]]; then
    export RUA_HARNESS_ROBOLAB_ENV="$harness_dir/.bench-data/robolab/env.sh"
  fi

  # RoboCasa
  if [[ -z "${RUA_HARNESS_ROBOCASA_PYTHON:-}" && -x "$harness_dir/.venvs/bench-robocasa/bin/python" ]]; then
    export RUA_HARNESS_ROBOCASA_PYTHON="$harness_dir/.venvs/bench-robocasa/bin/python"
  fi
  if [[ -z "${RUA_HARNESS_ROBOCASA_ENV:-}" && "${RUA_HARNESS_ROBOCASA_PYTHON:-}" == "$harness_dir/.venvs/bench-robocasa/"* && -f "$harness_dir/.venvs/bench-robocasa/bench-env.sh" ]]; then
    export RUA_HARNESS_ROBOCASA_ENV="$harness_dir/.venvs/bench-robocasa/bench-env.sh"
  fi

  # RoboTwin 2.0
  if [[ -z "${RUA_HARNESS_ROBOTWIN_PYTHON:-}" && -x "$harness_dir/.venvs/bench-robotwin/bin/python" ]]; then
    export RUA_HARNESS_ROBOTWIN_PYTHON="$harness_dir/.venvs/bench-robotwin/bin/python"
  fi
  if [[ -z "${RUA_HARNESS_ROBOTWIN_ENV:-}" && "${RUA_HARNESS_ROBOTWIN_PYTHON:-}" == "$harness_dir/.venvs/bench-robotwin/"* && -f "$harness_dir/.bench-data/robotwin/env.sh" ]]; then
    export RUA_HARNESS_ROBOTWIN_ENV="$harness_dir/.bench-data/robotwin/env.sh"
  fi

  # vLLM serving Python (scripts/install.sh server or verl)
  if [[ -z "${PYTHON_BIN:-}" ]]; then
    local wd
    for wd in ${work_dirs[@]+"${work_dirs[@]}"}; do
      if [[ -x "$wd/envs/server/bin/python" ]]; then
        export PYTHON_BIN="$wd/envs/server/bin/python"
        break
      elif [[ -x "$wd/envs/verl/bin/python" ]]; then
        export PYTHON_BIN="$wd/envs/verl/bin/python"
        break
      fi
    done
  fi
}

_eval_cleanup() {
  for pid in "${_EVAL_SERVER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}

_http_ready() {
  local url=$1
  "${PYTHON:-python3}" - "$url" <<'PY' >/dev/null 2>&1
import sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(sys.argv[1], timeout=2) as r:
    sys.exit(0 if r.status == 200 else 1)
PY
}

_resolve_eval_gpus() {
  # Detect available GPU indices once so server (VLLM_GPUS) and client (SIM_GPUS/EGL/SAM3_GPU)
  # automatically sit on separate cards whenever the machine has spare GPUs.
  local all_gpus=()
  if command -v nvidia-smi >/dev/null 2>&1; then
    while IFS= read -r idx; do
      [[ -n "$idx" ]] && all_gpus+=("$idx")
    done < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
  fi
  local n_gpus=${#all_gpus[@]}

  if [[ -z "${VLLM_GPUS:-}" ]]; then
    if (( n_gpus >= 3 )); then
      VLLM_GPUS="${all_gpus[0]},${all_gpus[1]}"
    elif (( n_gpus == 2 )); then
      # On a 2-GPU box: GPU 0 for vLLM (single-card B200/H100), GPU 1 for sim + SAM3
      VLLM_GPUS="${all_gpus[0]}"
    else
      VLLM_GPUS="0"
    fi
  fi

  if [[ -z "${SIM_GPUS:-}" ]]; then
    local free_gpus=()
    local g
    if (( n_gpus > 0 )); then
      for g in "${all_gpus[@]}"; do
        if [[ ",${VLLM_GPUS}," != *",${g},"* ]]; then
          free_gpus+=("$g")
        fi
      done
    fi
    if (( ${#free_gpus[@]} > 0 )); then
      SIM_GPUS=$(IFS=,; echo "${free_gpus[*]}")
    else
      SIM_GPUS="${VLLM_GPUS%%,*}"
    fi
  fi

  local first_sim_gpu="${SIM_GPUS%%,*}"
  EGL=${EGL:-$first_sim_gpu}
  SAM3_GPU=${SAM3_GPU:-$first_sim_gpu}

  # If SAM3 or simulator shares a GPU with vLLM, default GPU_MEM_UTIL to 0.65 to prevent OOM
  if [[ -z "${GPU_MEM_UTIL:-}" ]]; then
    if [[ ",${VLLM_GPUS}," == *",${SAM3_GPU},"* || ",${VLLM_GPUS}," == *",${EGL},"* ]]; then
      GPU_MEM_UTIL=0.65
    else
      GPU_MEM_UTIL=0.85
    fi
  fi

  export VLLM_GPUS SIM_GPUS EGL SAM3_GPU GPU_MEM_UTIL
}

start_eval_backend_if_needed() {
  # Exports API_BASE, MODEL, SAM3_URL, VLLM_GPUS, SIM_GPUS, EGL, SAM3_GPU for the caller.
  _resolve_eval_gpus

  SERVED_NAME=${SERVED_NAME:-fast-rua-qwen27b}
  VLLM_PORT=${VLLM_PORT:-18080}
  GW_PORT=${GW_PORT:-48710}
  SAM3_PORT=${SAM3_PORT:-18300}
  SAM3_URL=${SAM3_URL:-http://127.0.0.1:${SAM3_PORT}}
  API_BASE=${API_BASE:-http://127.0.0.1:${GW_PORT}/v1}
  MODEL=${MODEL:-$SERVED_NAME}

  if [[ -z "${MODEL_PATH:-}" ]]; then
    return 0
  fi

  trap _eval_cleanup EXIT INT TERM

  local spec_method=${SPEC_METHOD:-dflash}
  local draft_model=${DRAFT_MODEL:-}
  local num_spec=${NUM_SPECULATIVE_TOKENS:-}
  local temperature=${TEMPERATURE:-1.0}
  local top_p=${TOP_P:-0.95}
  local py_bin=${PYTHON_BIN:-${PYTHON:-python3}}
  local log_dir=${SERVER_LOG_DIR:-${OUT_DIR:-$ROOT/runs/eval_server}/server_logs}
  mkdir -p "$log_dir"

  echo "[eval] GPU plan: VLLM_GPUS=${VLLM_GPUS} (mem=${GPU_MEM_UTIL}), SAM3_GPU=${SAM3_GPU}, SIM_GPUS=${SIM_GPUS} (EGL=${EGL})"

  # 1) Start SAM3 if not already healthy and checkpoint is provided
  if ! _http_ready "${SAM3_URL}/health"; then
    if [[ -n "${SAM3_CHECKPOINT_PATH:-}" ]]; then
      echo "[eval] Starting SAM3 on GPU ${SAM3_GPU} port ${SAM3_PORT}..."
      SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT_PATH" \
        bash "$ROOT/harness/scripts/sam3_service.sh" start "$SAM3_GPU" "$SAM3_PORT"
    else
      echo "[eval] Warning: SAM3 not healthy at ${SAM3_URL} and SAM3_CHECKPOINT_PATH is unset; continuing." >&2
    fi
  fi

  # 2) Start vLLM (defaults to SPEC_METHOD=dflash)
  echo "[eval] Starting vLLM (${SERVED_NAME}, SPEC_METHOD=${spec_method}) on GPUs ${VLLM_GPUS} port ${VLLM_PORT}..."
  CUDA_VISIBLE_DEVICES="$VLLM_GPUS" \
  MODEL_PATH="$MODEL_PATH" \
  SERVED_NAME="$SERVED_NAME" \
  PORT="$VLLM_PORT" \
  SPEC_METHOD="$spec_method" \
  DRAFT_MODEL="$draft_model" \
  NUM_SPECULATIVE_TOKENS="$num_spec" \
  GPU_MEM_UTIL="$GPU_MEM_UTIL" \
  TEMPERATURE="$temperature" \
  TOP_P="$top_p" \
  PYTHON_BIN="$py_bin" \
    bash "$ROOT/serving/serve_vllm.sh" > "$log_dir/vllm.log" 2>&1 &
  _EVAL_SERVER_PIDS+=($!)
  local vllm_pid=${_EVAL_SERVER_PIDS[-1]}

  echo "[eval] Waiting for vLLM at http://127.0.0.1:${VLLM_PORT}/v1/models (log: $log_dir/vllm.log)..."
  "$py_bin" - "$VLLM_PORT" "$vllm_pid" <<'PY'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 600:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"[eval] vLLM process (pid={pid}) exited early; check vllm.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            if r.status == 200:
                print(f"[eval] vLLM ready in {time.time() - t0:.1f}s")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(2)
sys.exit("[eval] Timed out waiting for vLLM")
PY

  # 3) Start local capture gateway
  echo "[eval] Starting local gateway on port ${GW_PORT}..."
  "$py_bin" -u "$ROOT/serving/local_gateway.py" \
    --port "$GW_PORT" \
    --model "$SERVED_NAME" \
    --upstream "http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
    --records-dir "$log_dir/gateway_records" \
    --temperature "$temperature" \
    --top-p "$top_p" \
    > "$log_dir/gateway.log" 2>&1 &
  _EVAL_SERVER_PIDS+=($!)
  local gw_pid=${_EVAL_SERVER_PIDS[-1]}

  "$py_bin" - "$GW_PORT" "$gw_pid" <<'PY'
import os, sys, time, urllib.request
port, pid = int(sys.argv[1]), int(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
t0 = time.time()
while time.time() - t0 < 60:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(f"[eval] Gateway process (pid={pid}) exited early; check gateway.log")
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                sys.exit(0)
    except Exception:
        pass
    time.sleep(1)
sys.exit("[eval] Timed out waiting for local_gateway.py")
PY

  API_BASE="http://127.0.0.1:${GW_PORT}/v1"
  MODEL="$SERVED_NAME"
}
