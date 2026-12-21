"""CPU-only contract checks for the optional RGB depth worker."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import numpy.testing as npt

from rua_harness.vision.cameras import Camera
from rua_harness.vision.wrist_depth import predict


class WristDepthTests(unittest.TestCase):
    def setUp(self):
        assets = tempfile.TemporaryDirectory()
        self.addCleanup(assets.cleanup)
        self.root = Path(assets.name)
        self.weights = self.root / "1_models/DA3-BASE/model.safetensors"
        for file in (self.weights, self.root / "5_references/Depth-Anything-3/src/depth_anything_3/api.py"):
            file.parent.mkdir(parents=True)
            file.touch()
        env = patch.dict(os.environ, RUA_GRASPGENX_ROOT=str(self.root), RUA_DA3_ROOT="", RUA_DA3_PYTHON="")
        env.start()
        self.addCleanup(env.stop)
        self.rgb = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        self.k = np.array([[12, 0, 2.1], [0, 13, 1.3], [0, 0, 1]])
        self.camera = Camera.from_cv("wrist", self.k, np.eye(4), 5, 4)
        self.depth = np.ones((4, 5), np.float32)
        self.depth[0, 0] = np.nan

    def worker(self, cmd, *, cwd, env, **kwargs):
        self.assertEqual(cmd[-1], str(self.weights))
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.work = Path(cwd)
        with np.load(self.work / "frame.npz", allow_pickle=False) as inputs:
            self.assertEqual(set(inputs.files), {"rgb", "k"})
            npt.assert_array_equal(inputs["rgb"], self.rgb)
            npt.assert_allclose(inputs["k"], self.k)
        np.save(self.work / "relative.npy", self.depth)
        return subprocess.CompletedProcess(cmd, 0)

    def test_current_rgb_and_intrinsics_only(self):
        with patch("subprocess.run", self.worker):
            npt.assert_array_equal(predict(self.rgb, self.camera), self.depth)
        self.assertFalse(self.work.exists())

    def test_separate_root_overrides_grasp_assets(self):
        with patch.dict(os.environ, RUA_DA3_ROOT=str(self.root), RUA_GRASPGENX_ROOT="/missing"), \
                patch("subprocess.run", self.worker):
            npt.assert_array_equal(predict(self.rgb, self.camera), self.depth)

    def test_reject_bad_rgb_calibration_or_missing_assets_before_launch(self):
        with patch("subprocess.run") as run:
            for image in (self.rgb[1:], self.rgb.astype(float), self.rgb[:, :, :1]):
                with self.assertRaises(ValueError):
                    predict(image, self.camera)
            with self.assertRaises(ValueError):
                predict(self.rgb, Camera("wrist", float("nan"), np.eye(4), 5, 4))
            with patch.dict(os.environ, RUA_GRASPGENX_ROOT=""), self.assertRaises(RuntimeError):
                predict(self.rgb, self.camera)
            self.weights.unlink()
            with self.assertRaises(FileNotFoundError):
                predict(self.rgb, self.camera)
            run.assert_not_called()

    def test_bad_results_rejected_and_cleaned_up(self):
        for result in (np.zeros_like(self.depth), np.ones((4, 2), np.float32), self.depth.astype(float),
                       np.full_like(self.depth, np.nan), np.full_like(self.depth, np.inf)):
            self.depth = result
            with patch("subprocess.run", self.worker), self.assertRaises(ValueError):
                predict(self.rgb, self.camera)
            self.assertFalse(self.work.exists())

    def test_timeout_and_worker_error(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("da3", 1)) as run:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                predict(self.rgb, self.camera, timeout=1)
            self.assertEqual(run.call_args.kwargs["timeout"], 1)
            self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1, "CUDA error")):
            with self.assertRaisesRegex(RuntimeError, "CUDA error"):
                predict(self.rgb, self.camera)
