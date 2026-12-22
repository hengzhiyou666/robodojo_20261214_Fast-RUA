"""Opt-in, one-shot AnyPlace inference on two segmented world point clouds.

The external worker owns the model and CUDA context. A pose maps the current
source to a prospective placement via P' = P @ R.T + t, in world metres.
Rigid transforms alone say nothing about collision, contact or reachability.
"""
from __future__ import annotations

from numbers import Real
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import BadZipFile

import numpy as np


_WORKER = Path(__file__).resolve().parents[3] / "scripts/anyplace_worker.py"


class AnyPlaceUnavailable(RuntimeError):
    """There is no usable placement prediction for this request."""


def enabled() -> bool:
    """An explicit opt-in. Installed assets alone never start inference."""
    return os.environ.get("RUA_ANYPLACE_ENABLED") == "1"


def _xyz(values, name):
    points = np.asarray(values)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 32
            or points.dtype.kind not in "fiu"):
        raise ValueError(f"Expected at least 32 {name} world points of shape (N, 3)")
    with np.errstate(over="ignore"):
        points = np.ascontiguousarray(points, dtype=np.float32)
    # The reference model fits a 3D bounding box around the target. Subtract
    # one point in double precision so a constant Z cannot gain rank from rounding.
    if (not np.isfinite(points).all() or len(np.unique(points, axis=0)) < 32
            or np.linalg.matrix_rank(points[1:].astype(float) - points[0]) < (3 if name == "target" else 2)):
        raise ValueError(f"Invalid or degenerate {name} cloud")
    return points


def _poses(values):
    if (values.ndim != 3 or values.shape[1:] != (4, 4) or not len(values)
            or values.dtype.kind != "f" or not np.isfinite(values).all()):
        raise ValueError("Expected finite AnyPlace relative transforms of shape (K, 4, 4)")
    poses = values.astype(float, copy=False)
    r = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4, rtol=0)
            or np.any(np.linalg.det(r) <= 0)):
        raise ValueError("AnyPlace returned a non-rigid transform")
    return poses


def _path(key, *, directory=False):
    value = os.environ.get(key)
    if not value:
        raise ValueError(f"Set {key} for local AnyPlace inference")
    # Resolving a Python symlink would discard the virtual environment.
    path = Path(value).expanduser().absolute()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"Invalid {key} path")
    return str(path)


def predict_with_stats(source_xyz, target_xyz, *, timeout_s=60.) -> tuple[np.ndarray, int | None]:
    """Return the predictions and optional peak CUDA allocation in bytes."""
    if not enabled():
        raise AnyPlaceUnavailable("AnyPlace disabled. Set RUA_ANYPLACE_ENABLED=1 to opt in.")
    try:
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, Real)
                or not np.isfinite(float(timeout_s)) or timeout_s <= 0):
            raise ValueError("Expected a positive finite timeout_s")
        source = _xyz(source_xyz, "source")
        target = _xyz(target_xyz, "target")
        root = _path("RUA_ANYPLACE_ROOT", directory=True)
        checkpoint = _path("RUA_ANYPLACE_CHECKPOINT")
        python = _path("RUA_ANYPLACE_PYTHON")
        if not _WORKER.is_file():
            raise ValueError("Missing AnyPlace worker")
        with tempfile.TemporaryDirectory(prefix="rua-anyplace-") as folder:
            work = Path(folder)
            np.savez(work / "x.npz", source=source, target=target)
            env = dict(os.environ, RUA_ANYPLACE_ROOT=root, RUA_ANYPLACE_CHECKPOINT=checkpoint,
                       RUA_ANYPLACE_PYTHON=python, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", MPLCONFIGDIR=folder, TMPDIR=folder,
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
            for key in ("PYTHONHOME", "PYTHONPATH"):
                env.pop(key, None)
            result = subprocess.run(
                [python, "-B", str(_WORKER), "--input", "x.npz", "--output", "y.npz"],
                cwd=folder, env=env, timeout=float(timeout_s), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            )
            if result.returncode:
                raise AnyPlaceUnavailable(f"AnyPlace exited {result.returncode}: {result.stdout.strip()[-400:]}")
            with np.load(work / "y.npz", allow_pickle=False) as result:
                poses = _poses(result["relative"])
                peak = result.get("peak_allocated_bytes")
                if peak is not None and (peak.shape != () or peak.dtype.kind not in "ui" or peak < 0):
                    raise ValueError("Invalid AnyPlace peak allocation")
                return poses, None if peak is None else int(peak)
    except subprocess.TimeoutExpired as exc:
        raise AnyPlaceUnavailable(f"AnyPlace timed out after {timeout_s:g} seconds") from exc
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as exc:
        raise AnyPlaceUnavailable(f"AnyPlace unavailable: {exc}") from exc


def predict(source_xyz, target_xyz, *, timeout_s=60.) -> np.ndarray:
    """Return K world-from-world source transforms or raise AnyPlaceUnavailable."""
    poses, _ = predict_with_stats(source_xyz, target_xyz, timeout_s=timeout_s)
    return poses
