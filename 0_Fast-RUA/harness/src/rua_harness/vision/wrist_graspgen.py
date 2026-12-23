"""Opt-in GraspGenX inference on world coordinates for the X5 wrist.

Use the local RGB agent's X5 generator and collision sweeps. Its PyTorch
installation and CUDA context live only for the duration of the request.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _preflight(root, gg, site, python):
    """Fail closed on missing offline assets or insufficient GPU headroom."""
    release = root / "1_models/GraspGenX/release"
    assets = gg / "ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/arx_x5"
    for path in (Path(python), gg / "graspgenx/__init__.py", site / "torch/__init__.py",
                 assets / "coll_mesh.obj", assets / "gripper.urdf"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for branch in ("gen", "dis"):
        folder = release / branch
        if not (folder / "config.yaml").is_file() or not any(folder.glob("*.pth")):
            raise FileNotFoundError(f"Missing GraspGenX weights or config in {folder}")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if gpu in ("", "-1"):
        raise RuntimeError("No CUDA device exposed")
    available = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=3, stderr=subprocess.STDOUT,
    )
    free_mib = int(available.strip())
    if free_mib < 3072:
        raise RuntimeError(f"GraspGenX requires 3072 MiB of free VRAM before starting, "
                           f"{free_mib} MiB available, {3072 - free_mib} MiB short")


def _points(points, name):
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"Expected finite {name} world XYZ in metres, shape (N, 3)")
    return xyz


def _check_poses(pool):
    n = len(pool["confidence"])
    for key in ("confidence", "risk", "occupied_voxels", "source_id"):
        values = pool[key]
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid GraspGenX {key}")
    if np.any((pool["confidence"] < 0) | (pool["confidence"] > 1)):
        raise ValueError("Invalid GraspGenX confidence range")
    for key in ("grasp_world", "pregrasp_world"):
        poses = pool[key]
        if (poses.shape != (n, 4, 4) or not np.isfinite(poses).all()
                or not np.allclose(poses[:, 3], [0, 0, 0, 1])):
            raise ValueError(f"Invalid GraspGenX {key}")
        r = poses[:, :3, :3]
        if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4) or np.any(np.linalg.det(r) < 0):
            raise ValueError(f"Non-rigid GraspGenX {key}")
    grasp, pre = pool["grasp_world"], pool["pregrasp_world"]
    if (not np.allclose(grasp[:, :3, :3], pre[:, :3, :3], atol=1e-5)
            or not np.allclose(grasp[:, :3, 3] - pre[:, :3, 3], 0.06 * grasp[:, :3, 0], atol=1e-5)):
        raise ValueError("Expected a straight 60 mm approach along link6 +X")


def generate(target, background, *, root=None, seed=0, timeout=40):
    """Return ranked X5 world-from-link6 poses and scores for a point set.

    Both input clouds are (N, 3) world points in metres. Background excludes
    the target and robot. An empty (0, 3) array disables obstacle evidence.
    Explicitly pass root or set RUA_GRASPGENX_ROOT to a local RGB agent
    checkout containing 1_models, 2_harness and 5_references.

    grasp_world and pregrasp_world are (N, 4, 4) flange transforms. For the
    Fast-RUA pad centre use slide(pose, rig.grasp_reach) on each. The approach
    axis is local +X, the closing axis is Y. confidence, risk, occupied_voxels
    and source_id follow the same order (descending confidence minus risk).
    Callers still need to check table clearance, contact and arm reachability.
    """
    target = _points(target, "target")
    background = _points(background, "background")
    if len(target) < 100:
        raise ValueError("GraspGenX needs at least 100 target points")
    root = root or os.environ.get("RUA_GRASPGENX_ROOT")
    if not root:
        raise RuntimeError("GraspGenX disabled. Configure RUA_GRASPGENX_ROOT to enable it.")
    root = Path(root).expanduser().resolve(strict=True)
    gg = root / "5_references/GraspGenX"
    site = (gg / ".venv/lib/python3.11/site-packages").resolve(strict=True)
    generator = (root / "2_harness/rgb_agent/grasp/generator.py").resolve(strict=True)
    # The original venv's python symlink may point to a retired installation.
    # Use the matching 3.11 interpreter and the generator's own dependencies.
    python = (sys.executable if sys.version_info[:2] == (3, 11)
              else Path(__file__).resolve().parents[3] / ".venvs/robodojo-policy/bin/python")
    _preflight(root, gg, site, python)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (gg, site))),
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="rua-wrist-grasp-") as work:
        np.savez(Path(work) / "cloud.npz", target=target, background=background)
        try:
            proc = subprocess.run(
                [str(python), "-B", generator, "--input", "cloud.npz", "--output", "poses.npz", "--seed", str(seed)],
                cwd=work, env=env, timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"GraspGenX process unavailable: {exc}") from exc
        if proc.returncode:
            raise RuntimeError(f"GraspGenX exited {proc.returncode}: {proc.stdout.strip()[-400:]}")
        with np.load(Path(work) / "poses.npz", allow_pickle=False) as f:
            pool = dict(f)
    _check_poses(pool)
    return pool
