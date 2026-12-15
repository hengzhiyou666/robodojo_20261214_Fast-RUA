#!/usr/bin/env bash
# Pass this launcher as RuaHarness --python. Only --prepare may use the network.
# Optional for slow PyPI connections: set ROBOLAB_PYPI_MIRROR to an HTTPS
# mirror root such as https://pypi.tuna.tsinghua.edu.cn. The lock hash still applies.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python="$root/envs/robolab/bin/python"
overlay="$root/envs/overlay-120"
lock="$root/../0_Fast-RUA/scripts/install/sim/robolab/uv.lock"

if [[ ! -x "$python" ]]; then
    echo "Missing RoboLab interpreter: $python" >&2
    exit 1
fi
installed=$("$python" -IB -c 'from importlib.metadata import version; print(version("gymnasium"))')
if [[ "$installed" != 1.2.0 ]]; then
    if [[ "${1:-}" == --prepare && ! -e "$overlay" ]]; then
        "$python" -IB - "$root" "$lock" <<'PY'
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZipFile

root, lock = map(Path, sys.argv[1:])
entry, = [p for p in tomllib.loads(lock.read_text())["package"]
          if p["name"] == "gymnasium" and p["version"] == "1.2.0"]
wheel, = [w for w in entry["wheels"] if w["url"].endswith("/gymnasium-1.2.0-py3-none-any.whl")]
cache = root / "wheels" / wheel["url"].split("/")[-1]
cache.parent.mkdir(exist_ok=True)
envs = root / "envs"
with tempfile.TemporaryDirectory(dir=envs) as tmp:
    path = cache if cache.exists() else Path(tmp) / cache.name
    if not path.exists():
        url = wheel["url"]
        mirror = os.getenv("ROBOLAB_PYPI_MIRROR", "").rstrip("/")
        if mirror:
            if not mirror.startswith("https://"):
                raise SystemExit("ROBOLAB_PYPI_MIRROR must use HTTPS")
            url = url.replace("https://files.pythonhosted.org", mirror, 1)
        subprocess.run(["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--retry", "3", "--connect-timeout", "10",
                        "--max-time", "90", "--output", str(path), url], check=True)
    if path.stat().st_size != wheel["size"] or "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != wheel["hash"]:
        raise SystemExit(f"Gymnasium wheel does not match {lock}")
    # This lock pins a pure Python wheel with no install scripts or native libraries.
    tree = Path(tmp) / "overlay"
    with ZipFile(path) as archive:
        archive.extractall(tree)
    if path != cache:
        path.rename(cache)
    tree.rename(envs / "overlay-120")
PY
    fi
    if [[ ! -f "$overlay/gymnasium-1.2.0.dist-info/METADATA" || ! -f "$overlay/gymnasium/__init__.py" ]]; then
        echo "Run bash 4_RoboLab/bin/sim-120.sh --prepare to enable Gymnasium 1.2.0." >&2
        exit 1
    fi
    export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ "${1:-}" == --prepare ]]; then
    exec "$python" -Bs -c 'import gymnasium as g
if g.__version__ != "1.2.0":
    raise SystemExit(f"Unexpected Gymnasium {g.__version__} from {g.__file__}")
print("Gymnasium", g.__version__, g.__file__)'
fi
exec "$python" -Bs "$@"
