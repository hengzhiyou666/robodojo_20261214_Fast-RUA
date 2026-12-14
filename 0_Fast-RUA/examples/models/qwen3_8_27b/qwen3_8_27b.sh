# shellcheck shell=bash disable=SC2034
# Backward-compatibility shim: canonical Qwen3.8-27B RL/eval recipe lives in rl/models/qwen3_8_27b.sh.
# Keep MODEL_REPO and MODEL_REVISION as literal lines so scripts/download_model.sh sed parsing still works.
MODEL_REPO=Qwen/Qwen3.8-27B
MODEL_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
# shellcheck source=../../../rl/models/qwen3_8_27b.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)/rl/models/qwen3_8_27b.sh"
