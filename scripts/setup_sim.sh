#!/usr/bin/env bash
# Recreate only the RoboDojo simulator. Never install into a caller's active environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
rt="$root/runtime"
venv="$rt/.venv-isaac"
repo="$root/3_benchmark/RoboDojo"
req="$root/requirements"
python="$venv/bin/python"
mode=${1:---install}
case "$mode" in
    --check|--install) ;;
    -h|--help) echo 'Usage: bash scripts/setup_sim.sh [--install | --check]'; exit 0 ;;
    *) echo "Unknown option $mode" >&2; exit 2 ;;
esac
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_USER=0
unset PYTHONHOME PYTHONPATH
if [[ "$mode" == --install ]]; then
    if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
        echo 'The pinned Isaac Sim wheels require Linux x86_64 with glibc >= 2.35.' >&2
        exit 1
    fi
    if [[ ! -f "$repo/third_party/IsaacLab/source/isaaclab/setup.py" ||
          ! -f "$repo/third_party/curobo/pyproject.toml" ]]; then
        echo 'Restore RoboDojo, IsaacLab and cuRobo sources first.' >&2
        exit 1
    fi
    if [[ -L "$venv" || ( -e "$venv" && ! -f "$venv/.managed-by-setup-sim" ) ]]; then
        echo "Existing simulator found at $venv. Use --check to inspect it or a fresh clone to install." >&2
        exit 1
    fi
    mkdir -p "$rt"
    if [[ ! -e "$venv" ]]; then
        base=${PYTHON311:-$(command -v python3.11 || true)}
        if [[ -z "$base" ]]; then
            command -v uv >/dev/null || { echo 'Set PYTHON311 or install uv.' >&2; exit 1; }
            export UV_PYTHON_INSTALL_DIR="$rt/python"
            uv python install --no-bin 3.11.16
            base=$(uv python find --managed-python 3.11.16)
        fi
        "$base" -IB -c 'import sys; assert sys.version_info[:2] == (3, 11), "Set PYTHON311 to a Python 3.11 executable"'
        "$base" -I -m venv "$venv"
        touch "$venv/.managed-by-setup-sim"
    fi
    if [[ ! -e "$rt/activate.sh" ]]; then
        cp "$root/scripts/activate_sim.sh" "$rt/activate.sh"
    fi
    export PIP_CACHE_DIR="$rt/xdg/cache/pip"
    install_sim_packages() {
        "$python" -I -m pip install --timeout 180 --retries 6 --no-deps "$@"
    }
    # Separate indexes prevent same-name CPU or stub packages from replacing GPU wheels.
    install_sim_packages 'pip==24.0'
    install_sim_packages -r "$req/sim-pypi.txt"
    install_sim_packages --no-index -r "$req/sim-vendor.txt"
    # Isaac Lab requires setuptools <82 at build time. Do not expose the simulator's newer
    # runtime setuptools to its build. cuRobo uses the pinned build backend in the venv.
    for name in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
        install_sim_packages -e "$repo/third_party/IsaacLab/source/$name"
    done
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.0+gd17b54ce \
        install_sim_packages --no-build-isolation -e "$repo/third_party/curobo[cu12]"
fi

[[ -x "$python" && -f "$rt/activate.sh" ]] || { echo 'Missing simulator. Run bash scripts/setup_sim.sh.' >&2; exit 1; }
# Only the known Starlette metadata conflict is allowed. The streaming API is unused by this task.
if ! report=$("$python" -IB -m pip check); then
    printf '%s\n' "$report" >&2
    if [[ "$report" != 'isaaclab 0.54.3 has requirement starlette==0.49.1, but you have starlette 0.45.3.' ]]; then
        exit 1
    fi
    echo 'Known Starlette conflict in Isaac Lab streaming. Keeping the Isaac Sim FastAPI pin for local evaluation.' >&2
fi
"$python" -IB - "$root" <<'PY'
from importlib import metadata, util
from pathlib import Path
import sys
root = Path(sys.argv[1])
runtime = root / "runtime/.venv-isaac"
repo = root / "3_benchmark/RoboDojo/third_party"
assert sys.version_info[:2] == (3, 11)
for name, expected in (("isaacsim", runtime), ("torch", runtime), ("isaaclab", repo / "IsaacLab"),
                       ("curobo", repo / "curobo"), ("cv2", runtime), ("websockets", runtime)):
    spec = util.find_spec(name)
    assert spec and spec.origin and Path(spec.origin).resolve().is_relative_to(expected.resolve()), (name, spec)
    print(name, spec.origin)
for name, version in {"isaacsim": "5.1.0.0", "torch": "2.7.0+cu128", "numpy": "1.26.0",
                      "torchvision": "0.22.0+cu128", "warp-lang": "1.11.0"}.items():
    assert metadata.version(name) == version, f"{name} must be {version}"
print("Simulator package and path checks passed. GPU access, asset downloads and simulation are separate tests.")
PY
