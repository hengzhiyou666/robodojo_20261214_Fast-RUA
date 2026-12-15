#!/bin/bash
# Standalone supervisor with a separate resource-limited systemd unit per simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tmp logs cache runs/robolab120-4b-s0/{completed,attempts}
if systemctl --user is-active --quiet lab-4b-120; then
    echo 'The RoboLab sweep is already active.'
    exit 0
fi
bin/sim-120.sh --prepare
/usr/bin/python3 -B bin/material-map.py
systemd-run --user --collect --unit=lab-4b-120 \
  --property=WorkingDirectory="$PWD" --property=Restart=on-failure --property=RestartSec=45s \
  --property=TimeoutStopSec=45s --property=MemoryMax=2G --property=CPUQuota=150% \
  --setenv=DISPLAY="${DISPLAY:-:1}" --setenv=XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}" \
  --setenv=PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  /bin/bash -c 'exec systemd-inhibit --what=idle --who=RoboLab --why="RoboLab evaluation in progress" /usr/bin/python3 -Bu bin/sweep120.py >>logs/sweep120.log 2>&1'
