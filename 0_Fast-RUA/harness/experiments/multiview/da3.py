"""Offline depth ablation, reusing the same DA3-BASE weights for both modes.

Use the same interpreter and PYTHONPATH as rua_harness.vision.wrist_depth.
The network receives RGB and calibration only. Both paths produce *relative*
optical Z on the input pixel grid. Fit and check metric scale separately.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from rua_harness.vision.cameras import Camera
from rua_harness.vision.cloud import MonocularDA3


def _calibration(camera: Camera):
    """Convert camera-to-world (+y up, -z forward) to DA3's OpenCV w2c."""
    k = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]], np.float32)
    pose = np.asarray(camera.pose, float)
    if (not np.isfinite(k).all() or min(camera.fx, camera.fy) <= 0
            or not (0 <= camera.cx < camera.width and 0 <= camera.cy < camera.height)
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("Invalid pinhole intrinsics or camera pose")
    w2c = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(pose)
    return k, w2c.astype(np.float32)


class DepthEngine:
    """One persistent model. The joint mode performs exactly one N-view forward."""

    def __init__(self):
        location = os.getenv("RUA_DA3_ROOT") or os.getenv("RUA_GRASPGENX_ROOT")
        if not location:
            raise RuntimeError("Configure RUA_DA3_ROOT or RUA_GRASPGENX_ROOT")
        weights = Path(location).expanduser() / "1_models/DA3-BASE/model.safetensors"
        self.mono = MonocularDA3(str(weights.resolve(strict=True)))

    def predict(self, images, cameras, *, joint=False):
        """Return float32 depth (N,H,W), with NaN for sky or missing observations."""
        if len(images) != len(cameras) or len(images) < (2 if joint else 1):
            raise ValueError("Expected one calibrated camera per image and multiple views for joint mode")
        h, w = cameras[0].height, cameras[0].width
        for rgb, cam in zip(images, cameras):
            if (rgb.shape != (h, w, 3) or rgb.dtype != np.uint8
                    or (cam.width, cam.height) != (w, h)):
                raise ValueError("Expected equal-sized calibrated RGB frames")
        calibration = [_calibration(c) for c in cameras]
        if not joint:
            return np.stack([self.mono.predict(rgb, c) for rgb, c in zip(images, cameras)])

        k, w2c = (np.stack(mats) for mats in zip(*calibration))
        if np.max(np.linalg.norm([c.position - cameras[0].position for c in cameras], axis=1)) < 1e-6:
            raise ValueError("Multi-view measurement requires a camera baseline")
        # CameraEnc models the FOV, assuming centered optics. Recenter using
        # the same padding convention as MonocularDA3, but a common canvas so
        # that the upstream input processor never implicitly crops any view.
        shifts = np.rint([w / 2, h / 2] - k[:, :2, 2]).astype(int)
        px, py = np.abs(shifts).max(axis=0)
        offsets = shifts + [px, py]
        padded = [
            np.pad(rgb, ((y, 2 * py - y), (x, 2 * px - x), (0, 0)))
            for rgb, (x, y) in zip(images, offsets)
        ]
        k[:, :2, 2] += offsets
        # MonocularDA3's subclass skips only the final predicted-pose alignment.
        # The original normalization, camera encoder and cross-image attention
        # still run on all views with the supplied camera geometry.
        result = self.mono.model.inference(
            image=padded, intrinsics=k, extrinsics=w2c, ref_view_strategy="first",
            align_to_input_ext_scale=False, process_res=504, process_res_method="upper_bound_resize",
        )
        raw = np.array(result.depth, dtype=np.float32, copy=True)
        if raw.ndim != 3 or len(raw) != len(images):
            raise ValueError("Expected one depth image for each input view")
        raw[(raw <= 0) | ~np.isfinite(raw)] = np.nan
        if result.sky is not None:
            raw[result.sky] = np.nan
        restored = np.empty((len(images), h, w), np.float32)
        for i, (x, y) in enumerate(offsets):
            z = cv2.resize(raw[i], (w + 2 * px, h + 2 * py), interpolation=cv2.INTER_NEAREST_EXACT)
            restored[i] = z[y:y + h, x:x + w]
        return restored
