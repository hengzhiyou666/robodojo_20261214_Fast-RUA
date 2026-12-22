"""Test the worker protocol on CPU without importing torch or external code."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


WORKER = Path(__file__).resolve().parents[1] / "scripts/anyplace_worker.py"
spec = importlib.util.spec_from_file_location("anyplace_worker", WORKER)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class TestAnyPlaceWorker(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(1).normal(size=(1600, 3)).astype("f") * .05

    def test_preserves_world_frame_and_sampling(self):
        cloud = self.points + np.array([.23, .54, .85], dtype="f")
        cloud[0] = cloud[1]
        for name in ("source", "target"):
            np.testing.assert_array_equal(worker.read_cloud({name: cloud}, name), cloud)

    def test_degenerate_target_and_planar_source(self):
        self.points[:, 2] = .734
        with self.assertRaisesRegex(ValueError, "planar"):
            worker.read_cloud({"target": self.points}, "target")
        self.assertEqual(len(worker.read_cloud({"source": self.points}, "source")), 1600)

    def test_rejects_invalid_cloud_before_gpu(self):
        for points in (self.points[:31], self.points[:, :2], self.points.astype("d"),
                       np.tile(self.points[0], (32, 1)), np.full_like(self.points, np.nan),
                       np.full_like(self.points, np.inf), np.eye(1, 3, dtype="f")):
            with self.subTest(shape=points.shape), self.assertRaises(ValueError):
                worker.read_cloud({"source": points}, "source")

    def test_cli_never_reads_pickled_points_or_creates_guessed_output(self):
        with TemporaryDirectory() as folder:
            src, dst = Path(folder) / "in.npz", Path(folder) / "out.npz"
            np.savez(src, source=np.array([object()]), target=self.points)
            command = [sys.executable, "-B", str(WORKER), "--input", str(src), "--output", str(dst)]
            env = {k: v for k, v in os.environ.items() if not k.startswith("RUA_ANYPLACE")}
            result = subprocess.run(command, text=True, env=env, capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("allow_pickle=False", result.stderr)
            self.assertFalse(dst.exists())

    def test_optional_grouping_extension_is_never_emulated(self):
        with self.assertRaisesRegex(RuntimeError, "KNN_CUDA"):
            worker._unsupported_knn(k=1)

    def test_refuses_unknown_weights_before_loading(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "anyplace/model/transformer/policy.py"
            model.parent.mkdir(parents=True)
            model.touch()
            other = root / "other.pth"
            other.write_bytes(b"not the pinned model")
            with self.assertRaisesRegex(ValueError, "anyplace_multitask"):
                worker.load_backend(root, other)
