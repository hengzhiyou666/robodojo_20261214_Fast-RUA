#!/usr/bin/env bash
# Linux x86_64. Requires uv, git and a supported NVIDIA driver for GPU execution.
# Run from any directory. Pass --check for a read-only import/version check.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
v="$root/0_Fast-RUA/harness/.venvs"
req="$root/requirements"
sam="$v/sam3-src"
sam_ref=e5c4f025d249bee7882e25251e6c331f3830d101
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
[[ "$(uname -sm)" == 'Linux x86_64' ]] || { echo 'Linux x86_64 required.' >&2; exit 1; }
[[ $# == 0 || ( $# == 1 && $1 == --check ) ]] || { echo 'Usage: setup_services.sh [--check]' >&2; exit 2; }
command -v git >/dev/null
command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 1; }

# Keep uv-managed interpreters under this checkout when system Python is unavailable.
export UV_PYTHON_INSTALL_DIR="$root/runtime/python"
py310="${PYTHON310:-3.10}"
py311="${PYTHON311:-3.11}"
if [[ -z "${PYTHON311:-}" && -x "$root/runtime/.venv-isaac/bin/python" ]]; then
    py311="$root/runtime/.venv-isaac/bin/python"
fi

fetch_sam() {
    # Fetch only the source tree and repository-level notices, not sample videos.
    local stage
    stage="$(mktemp -d "$v/.sam3-fetch.XXXXXX")"
    git -C "$stage" init -q
    git -C "$stage" remote add origin https://github.com/facebookresearch/sam3.git
    git -C "$stage" sparse-checkout init --cone
    git -C "$stage" sparse-checkout set sam3
    git -C "$stage" fetch --depth=1 --filter=blob:none origin "$sam_ref"
    git -C "$stage" checkout --detach "$sam_ref"
    mv -T -- "$stage" "$sam"
}

check_version() {
    local env="$1" version="$2"
    "$env/bin/python" -IB - "$version" <<'PY'
import sys, site
assert '.'.join(map(str, sys.version_info[:2])) == sys.argv[1], sys.version
assert not site.ENABLE_USER_SITE
assert not any('dist-packages' in p or ('site-packages' in p and not p.startswith(sys.prefix+'/'))
               for p in sys.path), sys.path
PY
}

install_env() {
    local name="$1" python="$2" version="$3"
    local env="$v/$name"
    local args=(-r "$req/services-$name.txt")
    [[ "$name" == robodojo-policy ]] || args+=(-r "$req/services-cu126.txt")
    if [[ ! -e "$env" ]]; then
        uv --no-config venv --no-project --python "$python" "$env"
        touch "$env/.managed-by-setup-services"
    elif [[ ! -f "$env/.managed-by-setup-services" || -L "$env" ]]; then
        printf 'Existing unmanaged environment preserved: %s\n' "$env" >&2
        return
    fi
    check_version "$env" "$version"
    uv --no-config pip install --python "$env/bin/python" --link-mode copy "${args[@]}"
    if [[ "$name" == sam3 ]]; then
        # Use the pinned package directly to retain its tokenizer data.
        printf '%s\n' "$sam" > "$env/lib/python3.10/site-packages/fast-rua-meta-sam3.pth"
    fi
}

if [[ $# == 0 ]]; then
    mkdir -p "$v"
    if [[ ! -e "$sam" ]]; then fetch_sam; fi
fi
[[ -d "$sam/.git" && "$(git -C "$sam" rev-parse HEAD)" == "$sam_ref" &&
    -s "$sam/sam3/assets/bpe_simple_vocab_16e6.txt.gz" ]] || {
    echo "Missing or unexpected SAM3 source. Expected $sam at $sam_ref." >&2
    exit 1
}
if [[ $# == 0 ]]; then
    install_env robodojo-policy "$py311" 3.11
    install_env model-server "$py310" 3.10
    install_env sam3 "$py310" 3.10
fi
for name in robodojo-policy model-server sam3; do
    env="$v/$name"
    version=3.10
    [[ "$name" != robodojo-policy ]] || version=3.11
    check_version "$env" "$version"
    uv --no-config pip check --python "$env/bin/python"
    HF_HUB_OFFLINE=1 "$env/bin/python" -IB - "$name" "$sam" "$req" <<'PY'
import sys
from pathlib import Path
from importlib.metadata import version
name, src, req = sys.argv[1:]
for line in (Path(req)/f"services-{name}.txt").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    pkg, pin = line.strip().split("==")
    assert version(pkg) == pin, (pkg, version(pkg), pin)
if name == "robodojo-policy":
    import cv2, h5py, httpx, msgpack_numpy, pydantic, websockets, yaml
else:
    import torch, torchvision
    assert torch.__version__ == "2.10.0+cu126" and torchvision.__version__ == "0.25.0+cu126"
    if name == "model-server":
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        from transformers.cli.serving.server import build_server
        from transformers.cli.serving.chat_completion import ChatCompletionHandler
    else:
        import sam3
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        assert Path(sam3.__file__).resolve().is_relative_to(Path(src).resolve())
    if torch.cuda.is_available():
        assert (torch.ones(1,device='cuda')+1).item() == 2
        print("GPU:", torch.cuda.get_device_name())
    else:
        print("WARNING: CUDA unavailable. Service inference needs an NVIDIA GPU.", file=sys.stderr)
print(f"{name}: package checks passed")
PY
done
