#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
systemd-run --user --collect --unit=lab-4b-test --property=WorkingDirectory="$PWD" --property=MemoryAccounting=yes --property=MemoryHigh=18G --property=MemoryMax=21G --property=MemorySwapMax=1G --property=TimeoutStopSec=18s --property=OOMPolicy=stop --setenv=DISPLAY="${DISPLAY:-:1}" --setenv=XAUTHORITY="${XAUTHORITY:-/run/user/1000/gdm/Xauthority}" --setenv=PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" /bin/bash bin/inside.sh "$@"
