#!/usr/bin/env python3
"""Single-use, offline AnyPlace multi-task inference for two metric point clouds.

The child process owns all optional imports and compatibility bindings. It
returns unranked object transforms only and has no robot or simulator access.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import numpy as np


CHECKPOINT_SHA256 = "d3d33f0a279633c25f252960a208d4b4447a756f0cff8e94be0faadc20dc5be5"


def read_cloud(archive, name):
    points = archive[name]
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must be a float32 Nx3 point cloud in metres")
    if not np.isfinite(points).all() or len(points) < 32:
        raise ValueError(f"{name} requires at least 32 finite points")
    if len(np.unique(points, axis=0)) < 32:
        raise ValueError(f"{name} contains too few unique points")
    # Preserve raw sampling and the original centroid for the reference FPS.
    rank = np.linalg.matrix_rank(points[1:].astype(float) - points[0])
    if rank < 2:
        raise ValueError(f"{name} must contain non-collinear points")
    if name == "target" and rank < 3:
        raise ValueError("planar target lacks depth for the AnyPlace oriented bounding box")
    return points


def _unsupported_knn(*args, **kwargs):
    raise RuntimeError("KNN_CUDA is not used by the pinned multi-task transformer")


def load_backend(root, checkpoint):
    if not (root / "anyplace/model/transformer/policy.py").is_file():
        raise ValueError("RUA_ANYPLACE_ROOT must be the official ac-rad/anyplace checkout")
    with checkpoint.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("expected the official anyplace_multitask/model.pth checkpoint")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("AnyPlace requires a CUDA device")
        torch.cuda.reset_peak_memory_stats()
        f.seek(0)
        # The official archive contains NumPy scalars in the training config.
        safe = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")),
                type(np.dtype("float32")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(safe):
            state = torch.load(f, map_location="cpu", weights_only=True)

    # An unused point grouper eagerly imports KNN_CUDA. Fail if any code
    # actually requests it. The original GPU FPS from torch_cluster is used.
    knn_api = ModuleType("knn_cuda")
    knn_api.KNN = _unsupported_knn
    sys.modules["knn_cuda"] = knn_api
    logger = logging.getLogger("anyplace")
    log_api = ModuleType("airobot")
    log_api.log_warn, log_api.log_debug = logger.warning, logger.debug
    sys.modules["airobot"] = log_api

    sys.path.insert(0, str(root))
    from anyplace.model.transformer.policy import NSMTransformerSingleTransformationRegression
    from anyplace.utils import util
    from anyplace.utils.anyplace.multistep_pose_regression_anyplace import multistep_regression_scene

    # The reference routine calls these even with viz=False. Never start MeshCat.
    util.meshcat_trimesh_show = util.meshcat_pcd_show = lambda *args, **kwargs: None
    config = state["args"]["model"]
    pose = config["refine_pose"]
    params = dict(config["nsm_transformer"])
    params.update(pose["model_kwargs"]["nsm_transformer"])
    model = NSMTransformerSingleTransformationRegression(feat_dim=pose["feat_dim"], **params)
    model.load_state_dict(state["refine_pose_model_state_dict"], strict=True)
    return model.cuda().eval(), multistep_regression_scene


def predict(source, target, root, checkpoint):
    import torch

    np.random.seed(0)
    torch.manual_seed(0)
    model, infer = load_backend(root, checkpoint)
    with torch.inference_mode(), redirect_stdout(io.StringIO()):
        # The local target is already cropped. The pinned low-level method
        # never uses the coarse scene grid, scale or mean.
        poses = infer(
            mc_vis=None, parent_pcd=target, child_pcd=source,
            coarse_aff_model=None, pose_refine_model=model, success_model=None,
            scene_scale=1.0, scene_mean=np.zeros(3), grid_pts=None, n_iters=50,
            init_k_val=5, no_sc_score=True, run_affordance=False, with_coll=False,
            timestep_emb_decay_factor=20, variable_size_crop=True, add_per_iter_noise=True,
            per_iter_noise_kwargs={"rot": {"angle_deg": 20, "rate": 6.5},
                                   "trans": {"trans_dist": 0.03, "rate": 5.5}})
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError("AnyPlace did not return a batch of 4x4 transforms")
    rotations = poses[:, :3, :3]
    if (not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
        raise ValueError("AnyPlace returned a non-rigid transform")
    return poses, torch.cuda.max_memory_allocated()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("output file already exists")
    with np.load(args.input, allow_pickle=False) as archive:
        source = read_cloud(archive, "source")
        target = read_cloud(archive, "target")
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=cache, ASTROPY_CONFIG_DIR=cache)
        poses, peak = predict(source, target, Path(os.environ["RUA_ANYPLACE_ROOT"]),
                              Path(os.environ["RUA_ANYPLACE_CHECKPOINT"]))
    with args.output.open("xb") as out:
        np.savez(out, relative=poses, peak_allocated_bytes=peak)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"AnyPlace worker failed ({type(exc).__name__}): {exc}")
