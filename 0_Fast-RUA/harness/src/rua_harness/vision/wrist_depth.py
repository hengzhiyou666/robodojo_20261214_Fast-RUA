"""One offline DA3-BASE prediction, isolated from the policy and grasp worker.

Only the current RGB image and pinhole intrinsics cross the process boundary.
The output is relative optical Z. Metric scale is fitted later on visible support.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .cameras import Camera


def predict(rgb: np.ndarray, camera: Camera, *, timeout: float = 40) -> np.ndarray:
    """Use the local DA3 assets in RUA_DA3_ROOT or the GraspGenX checkout."""
    rgb = np.asarray(rgb)
    h, w = camera.height, camera.width
    if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3) or min(h, w) <= 0:
        raise ValueError("Expected calibrated uint8 RGB")
    k = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    if (not np.isfinite(k).all() or min(camera.fx, camera.fy) <= 0
            or not (0 <= camera.cx < w and 0 <= camera.cy < h)):
        raise ValueError("Invalid camera intrinsics")
    location = os.getenv("RUA_DA3_ROOT") or os.getenv("RUA_GRASPGENX_ROOT")
    if not location:
        raise RuntimeError("Configure RUA_DA3_ROOT or RUA_GRASPGENX_ROOT for local DA3")
    root = Path(location).expanduser().resolve(strict=True)
    weights = root / "1_models/DA3-BASE/model.safetensors"
    da3 = root / "5_references/Depth-Anything-3/src"
    site = root / ".venv-da3/lib/python3.11/site-packages"
    src = Path(__file__).resolve().parents[2]
    bundled = src.parents[2] / "runtime/.venv-isaac/bin/python"
    # Preserve the venv symlink, as resolving it would drop its package search path.
    python = Path(os.getenv("RUA_DA3_PYTHON") or (bundled if bundled.is_file() else sys.executable))
    python = python.expanduser().absolute()
    for path in (weights, da3 / "depth_anything_3/api.py", python):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive DA3 timeout")
    with tempfile.TemporaryDirectory(prefix="rua-wrist-depth-") as work:
        frame = Path(work) / "frame.npz"
        np.savez(frame, rgb=rgb, k=k)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (src, da3, site))),
                   PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                   MPLCONFIGDIR=work, TORCH_HOME=work)
        try:
            result = subprocess.run(
                [str(python), "-B", "-m", __name__, str(weights)], cwd=work, env=env,
                timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"DA3 worker unavailable: {exc}") from exc
        if result.returncode:
            raise RuntimeError(f"DA3 exited {result.returncode}: {result.stdout.strip()[-400:]}")
        depth = np.load(Path(work) / "relative.npy", allow_pickle=False)
    # MonocularDA3 marks sky and invalid pixels with NaN.
    valid = np.isfinite(depth)
    if (depth.shape != (h, w) or depth.dtype != np.float32 or not valid.any()
            or np.isinf(depth).any() or (depth[valid] <= 0).any()):
        raise ValueError("Invalid DA3 relative depth")
    return depth


if __name__ == "__main__":
    from .cloud import MonocularDA3

    with np.load("frame.npz", allow_pickle=False) as inputs:
        image, k = inputs["rgb"], inputs["k"]
    camera = Camera.from_cv("wrist", k, np.eye(4), image.shape[1], image.shape[0])
    prediction = MonocularDA3(sys.argv[1]).predict(image, camera)
    np.save("relative.npy", prediction, allow_pickle=False)
