# Qwen3.8-27B RL Training (Compatibility Directory)

The shared Qwen3.8-27B model recipe and online GRPO RL launcher now live under [`rl/`](../../../../rl/README.md):

- **Model recipe**: [`rl/models/qwen3_8_27b.sh`](../../../../rl/models/qwen3_8_27b.sh)
- **Shared GRPO launcher**: [`rl/scripts/_launch_grpo.sh`](../../../../rl/scripts/_launch_grpo.sh)
- **Fast-RUA 3D `rua_harness` LIBERO RL entry point**: [`rl/scripts/run_rl_libero.sh`](../../../../rl/scripts/run_rl_libero.sh)

## Recommended RL Entry Point

To run online GRPO RL with the Fast-RUA 3D perception & control harness (`harness/`) and adaptive initial-state downweighting across all four LIBERO suites, use [`rl/scripts/run_rl_libero.sh`](../../../../rl/scripts/run_rl_libero.sh) (see [`rl/README.md`](../../../../rl/README.md) and [`src/fast_rua/envs/rua_harness/README.md`](../../../../src/fast_rua/envs/rua_harness/README.md)):

```bash
export WORK_DIR=<work dir> RAY_ADDRESS=<head ip>:6379
export GPU=b200   # b200 | h100 | gb300

TRAIN_NNODES=1 ROLLOUT_NNODES=1 MODEL=<sft model dir> RUN=<run dir> \
  bash rl/scripts/run_rl_libero.sh
```

### Adaptive Initial-State Downweighting

Enabled by default in `rl/scripts/run_rl_libero.sh` via `trainer.v1.sampler.initial_state_sampling.enable=true`:
after a complete rollout group succeeds on all `N` trajectories (`reward = 1`), future draws of that initial state are skipped with probability `skip_probability` (default `0.8`), while the remaining `20%` continue to sample so regressions are detected and restored automatically (`recovery_groups`, `recovery_min_failures`). Metrics are logged under `training/initial_state_sampling/`.

## Backward-Compatibility Shims

The following files remain in this directory as thin compatibility wrappers forwarding to `rl/`:

- [`examples/models/qwen3_8_27b/qwen3_8_27b.sh`](../qwen3_8_27b.sh) → forwards to `rl/models/qwen3_8_27b.sh`
- [`examples/models/qwen3_8_27b/train/run_stage1.sh`](run_stage1.sh) → forwards to `rl/scripts/_launch_grpo.sh`

## Evaluation

See [`examples/eval/README.md`](../../../eval/README.md) for unified one-command 3D `rua_harness` evaluation scripts across LIBERO, RoboLab-120, RoboTwin 2.0, RoboCasa, RoboDojo, and physical Franka FR3.
