"""Optional single-RGB reconstruction from DA3-BASE and two SAM3 masks.

The support is a calibrated horizontal plane. Only its visible, unoccupied
pixels set the scale. No object dimensions, wrist view or depth observation
are inputs. The default Scene measurement and remeasurement stay independent.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cameras import Camera
from .rgbd import DepthView


class MonocularDA3:
    """Reuse one DA3-BASE instance in the optional inference process."""

    def __init__(self, weights):
        from depth_anything_3.api import DepthAnything3
        from safetensors.torch import load_model

        class SingleView(DepthAnything3):
            # As in the earlier eval_mono.py, supply the FOV but skip pose
            # alignment. One camera cannot determine a metric baseline.
            def _align_to_input_extrinsics_intrinsics(
                self, extrinsics, intrinsics, prediction, align_to_input_ext_scale=True
            ):
                return prediction

        self.model = SingleView(model_name="da3-base").cuda().eval()
        load_model(self.model, str(weights), strict=True, device=str(next(self.model.parameters()).device))

    def predict(self, rgb: np.ndarray, camera: Camera) -> np.ndarray:
        """Relative optical Z on the unmodified image's pixel grid."""
        h, w = camera.height, camera.width
        if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected calibrated uint8 RGB")
        k = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]], np.float32)
        if not np.isfinite(k).all() or min(camera.fx, camera.fy) <= 0:
            raise ValueError("Invalid camera intrinsics")
        if not (0 <= camera.cx < w and 0 <= camera.cy < h):
            raise ValueError("Principal point outside image")
        # DA3 assumes a centred principal point. Restore the crop after inference.
        dx, dy = np.rint([w / 2 - camera.cx, h / 2 - camera.cy]).astype(int)
        x, y = abs(dx) + dx, abs(dy) + dy
        padded = np.pad(rgb, ((y, abs(dy) - dy), (x, abs(dx) - dx), (0, 0)))
        k[:2, 2] += [x, y]
        result = self.model.inference(
            image=[padded], intrinsics=k[None], extrinsics=np.eye(4, dtype=np.float32)[None],
            align_to_input_ext_scale=False, process_res=504, process_res_method="upper_bound_resize",
        )
        raw = np.array(result.depth[0], dtype=np.float32, copy=True)
        raw[(raw <= 0) | ~np.isfinite(raw)] = np.nan
        if result.sky is not None:
            raw[result.sky[0]] = np.nan
        z = cv2.resize(raw, padded.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        return z[y:y + h, x:x + w].copy()


@dataclass
class ObjectCloud:
    xyz_m: np.ndarray
    uv: np.ndarray
    scale: float
    fit_pixels: int
    check_pixels: int
    plane_median_abs_m: float
    plane_p90_abs_m: float


def _plane_scale(relative, target, support, camera, plane_z):
    """Fit a local scale and check it on separate blocks of the support."""
    # Use one object diagonal around the mask to limit wide-field scale drift.
    _, _, w, h = cv2.boundingRect(target.astype(np.uint8))
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 5)
    radius = max(1, round(min(relative.shape) / 100))
    clear = cv2.erode((support & ~target).astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))
    y, x = np.nonzero((clear > 0) & (distance <= np.hypot(w, h)) & np.isfinite(relative) & (relative > 0))
    uv = np.column_stack((x, y))
    xyz = camera.on_plane(uv, plane_z)
    z = camera.project(xyz)[1]
    good = np.isfinite(z) & (z > 0)
    block = max(4, round(min(relative.shape) / 20))
    train = ((x // block + y // block) % 2 == 0)
    fit, check = good & train, good & ~train
    if min(fit.sum(), check.sum()) < 128:
        raise ValueError("Insufficient visible support near the object to estimate and verify scale")
    ratios = z[good] / relative[y[good], x[good]]
    scale = float(np.median(ratios[train[good]]))
    # A point at the wrong distance on a ray has a proportional height error.
    error = abs(camera.position[2] - plane_z) * np.abs(1 - scale / ratios[~train[good]])
    median, p90 = np.percentile(error, [50, 90])
    return scale, int(fit.sum()), int(check.sum()), float(median), float(p90)


def _supported(z, mask):
    """Same isolated-spike test as rgb_agent/perception/cloud.py, restricted to the target."""
    valid = mask & np.isfinite(z) & (z > 0)
    y, x = np.nonzero(valid)
    padded = np.pad(np.where(valid, z, 0), 1)
    neighbours = np.stack([padded[y + i, x + j] for i in range(3) for j in range(3) if (i, j) != (1, 1)])
    nearby = np.abs(neighbours - z[y, x]) <= 0.04 * z[y, x]
    keep = ((neighbours > 0).sum(axis=0) < 5) | nearby.any(axis=0)
    return x[keep], y[keep]


def build_cloud(rgb, relative, target, support, camera: Camera, plane_z: float) -> ObjectCloud:
    """Visible world XYZ in metres with corresponding source pixels (column, row).

    Keep signed heights including possible estimates below the support for
    diagnostics. Plane residuals describe the support, not object accuracy.
    """
    shape = camera.height, camera.width
    if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8 or any(
        np.shape(a) != shape for a in (relative, target, support)
    ):
        raise ValueError("RGB, relative depth, masks and calibration must share a pixel grid")
    target, support = np.asarray(target, bool), np.asarray(support, bool)
    if not target.any() or not np.isfinite(plane_z):
        raise ValueError("Expected a target mask and a calibrated plane")
    relative = np.asarray(relative, np.float32)
    stats = _plane_scale(relative, target, support, camera, plane_z)
    z = relative * stats[0]
    x, y = _supported(z, target)
    if not len(x):
        raise ValueError("No valid predicted depth on the target")
    view = DepthView(camera.name, rgb, z, camera, np.zeros(shape, bool))
    xyz = view.back_project(x, y, z[y, x].astype(float))
    return ObjectCloud(xyz.astype(np.float32), np.column_stack((x, y)), *stats)


@dataclass(frozen=True)
class GraspScene:
    """Disjoint observations from one RGB frame, in the same world frame."""
    target: ObjectCloud
    background: np.ndarray


def build_grasp_scene(rgb, relative, target, support, robot, camera: Camera, plane_z: float) -> GraspScene:
    """Use bare support only to set scale. Keep *all* other visible obstacles.

    Exclude the entire target silhouette from obstacle evidence, even where
    the object estimator discarded a spike. Do not fill occluded table pixels.
    """
    shape = camera.height, camera.width
    if any(np.shape(a) != shape for a in (robot, target, support)):
        raise ValueError("Scene masks must share the camera pixel grid")
    robot, target, support = (np.asarray(a, bool) for a in (robot, target, support))
    cloud = build_cloud(rgb, relative, target & ~robot, support & ~robot & ~target, camera, plane_z)
    z = np.asarray(relative, np.float32) * cloud.scale
    y, x = np.nonzero(~(target | robot) & np.isfinite(z) & (z > 0))
    if not len(x):
        raise ValueError("No valid background depth")
    view = DepthView(camera.name, rgb, z, camera, robot)
    background = view.back_project(x, y, z[y, x].astype(float))
    return GraspScene(cloud, background.astype(np.float32))
