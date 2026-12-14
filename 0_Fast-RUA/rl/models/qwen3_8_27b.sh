# shellcheck shell=bash disable=SC2034
# Sourced, not run: Qwen3.8-27B for a recipe, which sets GPU, MODEL (the weights), RUN and MAX_MODEL_LEN (the run's
# longest sequence, at most the model's 262144). It gets the model's arguments of every run (MODEL_ARGS), its replicas'
# and its actor's on the GPU (MODEL_ROLLOUT_ARGS, MODEL_TRAINING_ARGS), a plain vLLM server's (MODEL_SERVER_ARGS), the
# modules verl imports for it (MODEL_MODULES), the sizes its own arithmetic needs (GPUS_PER_NODE, TP and
# SESSIONS_PER_REPLICA; a TP or SESSIONS_PER_REPLICA the recipe set wins) and model_image_tokens.
#
# Hardware presets live in rl/configs/hardware/{b200,h100,gb300}.yaml (override via HARDWARE_CONFIG=/path/to/hw.yaml).

# the base model on the Hugging Face Hub and its revision, which scripts/download_model.sh downloads
MODEL_REPO=Qwen/Qwen3.8-27B
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
# the model's answer parser, registered under rollout.multi_turn.format
MODEL_MODULES=fast_rua.models.qwen3_5.tool_parser
# sessions a replica keeps generating, refilled as groups finish
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-32}

# A <width> x <height> frame in the model's tokens: Qwen3.x-VL's 16 px patches merged 2 x 2, each side rounded to whole
# tokens.
model_image_tokens() {
  local token_px=32
  local columns=$((($1 + token_px / 2) / token_px))
  local rows=$((($2 + token_px / 2) / token_px))
  echo $((columns * rows))
}

_MODEL_ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
_pick_model_yaml_python() {
  local cands=()
  [[ -n "${YAML_PYTHON:-}" ]] && cands+=("$YAML_PYTHON")
  [[ -n "${VERL_ENV:-}" ]] && cands+=("$VERL_ENV/bin/python")
  [[ -n "${WORK_DIR:-}" ]] && cands+=("$WORK_DIR/envs/verl/bin/python")
  [[ -x "$_MODEL_ROOT/work/envs/verl/bin/python" ]] && cands+=("$_MODEL_ROOT/work/envs/verl/bin/python")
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
_YAML_PY=$(_pick_model_yaml_python)
HARDWARE_CONFIG=${HARDWARE_CONFIG:-$_MODEL_ROOT/rl/configs/hardware/${GPU}.yaml}
if [[ ! -f "$HARDWARE_CONFIG" ]]; then
  echo "unknown GPU $GPU (expected preset at $HARDWARE_CONFIG; supported: gb300 | b200 | h100)" >&2
  exit 1
fi

_hw_cfg() { "$_YAML_PY" "$_MODEL_ROOT/scripts/_read_yaml.py" "$HARDWARE_CONFIG" "$1" "${2:-}"; }
_py_bool() { [[ "$1" == "true" || "$1" == "True" ]] && echo "True" || echo "False"; }

GPUS_PER_NODE=$(_hw_cfg gpus_per_node)
TP=${TP:-$(_hw_cfg tensor_model_parallel_size)}
SP=$(_hw_cfg ulysses_sequence_parallel_size)
FSDP_SIZE=$(_hw_cfg fsdp_size)
ATTN_IMPL=$(_hw_cfg attn_implementation)
RETAIN_ATTN=$(_hw_cfg gradient_checkpointing_retain_attention true)
_TOK_PER_GPU_RAW=$(_hw_cfg ppo_max_token_len_per_gpu auto)
if [[ "$_TOK_PER_GPU_RAW" == "auto" ]]; then
  TOK_PER_GPU=$(((${MAX_MODEL_LEN:-139264} + SP - 1) / SP))
else
  TOK_PER_GPU=$_TOK_PER_GPU_RAW
fi

if [[ "$(_hw_cfg use_trtllm_attention false)" == "true" ]]; then
  TRTLLM_ARGS=("+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_config={use_trtllm_attention: true}")
else
  TRTLLM_ARGS=()
fi

if [[ "$(_hw_cfg lmcache.enable false)" == "true" ]]; then
  _LMCACHE_L1=$(_hw_cfg lmcache.l1_size_gb 700)
  _LMCACHE_CHUNK=$(_hw_cfg lmcache.chunk_size 784)
  LMCACHE_ARGS=(
    "+actor_rollout_ref.rollout.custom.lmcache={enable: true, log_dir: ${RUN:-}/lmcache, l1_size_gb: ${_LMCACHE_L1}}"
    "+actor_rollout_ref.rollout.custom.lmcache.chunk_size=${_LMCACHE_CHUNK}"
  )
else
  LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
fi

if [[ "$(_hw_cfg enable_activation_offload false)" == "true" ]]; then
  ACTIVATION_OFFLOAD_ARGS=(actor_rollout_ref.model.enable_activation_offload=True)
else
  ACTIVATION_OFFLOAD_ARGS=()
fi

TQ_NODE_RESOURCE=$(_hw_cfg transfer_queue_node_resource rollout)
_PARAM_OFFLOAD=$(_py_bool "$(_hw_cfg param_offload false)")
_OPTIM_OFFLOAD=$(_py_bool "$(_hw_cfg optimizer_offload true)")
_OPTIM_OFFLOAD_STEP=$(_py_bool "$(_hw_cfg optimizer_offload_step true)")
_USE_LIGER=$(_hw_cfg use_liger true)
_STANDALONE_GPU_MEM=$(_hw_cfg standalone_gpu_memory_utilization 0.85)

MODEL_ARGS=(
  # the Qwen3.5 family's own config (src/fast_rua/models/qwen3_5/config.yaml): its training kernels and its rollout
  # kernels, with their GPU backends for Blackwell and Hopper, and what stays in fp32. The training kernels' GPU
  # backend or the rollout kernels off: actor.fsdp_config.use_gpu_backend=false or rollout.kernels=null
  +qwen3_5=config
  actor_rollout_ref.model.path="${MODEL:-}"
  actor_rollout_ref.model.trust_remote_code=True
  "+actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL"
  +data.apply_chat_template_kwargs.enable_thinking=true
  +data.apply_chat_template_kwargs.reasoning_effort=low
)

MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  "${TRTLLM_ARGS[@]}"
  "${LMCACHE_ARGS[@]}"
  # what a replica's engine takes of its GPUs: the weight sync's receiver (its NCCL buffers, 2 x the bucket, and
  # its merge buffer for the largest tensor) and the LMCache sidecar's CUDA context must fit in the rest
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization="$_STANDALONE_GPU_MEM"
)

MODEL_TRAINING_ARGS=(
  actor_rollout_ref.model.gradient_checkpointing_retain_attention="$RETAIN_ATTN"
  # Liger's SwiGLU in the actor's step; the norms are the family's own
  actor_rollout_ref.model.use_liger="$_USE_LIGER"
  "${ACTIVATION_OFFLOAD_ARGS[@]}"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$SP"
  actor_rollout_ref.actor.fsdp_config.fsdp_size="$FSDP_SIZE"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOK_PER_GPU"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$TOK_PER_GPU"
  # the AdamW moments stay on the host and come onto the GPU for optimizer.step() only, the parameters stay on it.
  # GB300: resident they add to the update peak past the GPU's memory with the score-centering backward. H100: the
  # kernels' streamed AdamW under optimizer_offload_step
  actor_rollout_ref.actor.fsdp_config.param_offload="$_PARAM_OFFLOAD"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$_OPTIM_OFFLOAD"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step="$_OPTIM_OFFLOAD_STEP"
  "+transfer_queue.backend.SimpleStorage.required_node_resource=$TQ_NODE_RESOURCE"
)

# the general evaluation's servers: the parser that splits the reasoning off, the cache mode of the Mamba layers
MODEL_SERVER_ARGS=(
  --reasoning-parser qwen3
  --mamba-cache-mode align
)
