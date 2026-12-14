#!/usr/bin/env bash
# Backward-compatibility wrapper: canonical shared GRPO RL launcher lives in rl/scripts/_launch_grpo.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)
exec bash "$ROOT/rl/scripts/_launch_grpo.sh" "$@"
