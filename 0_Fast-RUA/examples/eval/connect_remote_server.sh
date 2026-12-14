#!/usr/bin/env bash
# Example helper for split Client/Server deployment (e.g., when vLLM + SAM3 run on a remote
# GPU server and the physical FR3 robot or simulator client runs on a separate workstation).
#
# Step 1 (On the GPU server):
#   MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
#   DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
#     bash examples/eval/start_eval_server.sh
#
# Step 2 (On the robot/client workstation — forwards local ports 48710 & 18300 to the GPU server):
#   REMOTE_HOST=user@gpu-server-ip REMOTE_PORT=22 \
#     bash examples/eval/connect_remote_server.sh
#
# Step 3 (In another terminal on the robot/client workstation — no MODEL_PATH needed):
#   ALLOW_MOTION=1 ROBOT_CONFIG=harness/config/fr3.local.json \
#   TASK_SKILL=write_whiteboard_math TASK="..." \
#     bash examples/eval/eval_franka_real.sh
set -euo pipefail

: "${REMOTE_HOST:?Set REMOTE_HOST=user@gpu-server-ip}"
REMOTE_PORT=${REMOTE_PORT:-22}
GW_PORT=${GW_PORT:-48710}
SAM3_PORT=${SAM3_PORT:-18300}

echo "[remote-tunnel] Forwarding local :${GW_PORT} (gateway) and :${SAM3_PORT} (SAM3) -> ${REMOTE_HOST}:${REMOTE_PORT}"
echo "[remote-tunnel] Press Ctrl+C to close the tunnel."
exec ssh -N \
  -p "$REMOTE_PORT" \
  -o ServerAliveInterval=20 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -L "${GW_PORT}:127.0.0.1:${GW_PORT}" \
  -L "${SAM3_PORT}:127.0.0.1:${SAM3_PORT}" \
  "$REMOTE_HOST"
