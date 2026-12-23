"""CPU contract tests for the isolated GraspGenX adapter."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import numpy.testing as npt

from rua_harness.vision.wrist_graspgen import _check_poses, generate


def _pool():
    grasp = np.eye(4)[None]
    grasp[0, :3, :3] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    grasp[0, :3, 3] = [0.15, 0.03, 0.85]
    pre = grasp.copy()
    pre[0, 2, 3] += 0.06
    return dict(grasp_world=grasp, pregrasp_world=pre, confidence=np.array([0.86]),
                occupied_voxels=np.array([0]), risk=np.array([0.]), source_id=np.array([0]))


class GraspGenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entry = self.root / "2_harness/rgb_agent/grasp/generator.py"
        self.entry.parent.mkdir(parents=True)
        self.entry.touch()
        gg = self.root / "5_references/GraspGenX"
        assets = gg / "ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/arx_x5"
        for path in (gg / ".venv/lib/python3.11/site-packages/torch/__init__.py",
                     gg / "graspgenx/__init__.py", assets / "coll_mesh.obj", assets / "gripper.urdf"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        for name in ("gen", "dis"):
            folder = self.root / "1_models/GraspGenX/release" / name
            folder.mkdir(parents=True)
            (folder / "config.yaml").touch()
            (folder / "model.pth").touch()
        memory = patch("subprocess.check_output", return_value="4096\n")
        self.memory = memory.start()
        self.addCleanup(memory.stop)
        devices = patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,3")
        devices.start()
        self.addCleanup(devices.stop)
        self.target = np.arange(324).reshape(-1, 3) / 1000
        self.background = np.array([[0., 0., 0.67], [0., 0.03, 0.70]])

    def test_isolated_request_preserves_world_coordinates(self):
        work = []

        def run(cmd, *, cwd, env, timeout, **kwargs):
            self.assertIn(self.entry, cmd)
            self.assertEqual(cmd[-2:], ["--seed", "12"])
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(timeout, 15)
            work.append(Path(cwd))
            with np.load(Path(cwd) / "cloud.npz", allow_pickle=False) as inputs:
                self.assertEqual(set(inputs.files), {"target", "background"})
                npt.assert_allclose(inputs["target"], self.target)
                npt.assert_allclose(inputs["background"], self.background)
            np.savez(Path(cwd) / "poses.npz", **_pool())
            return subprocess.CompletedProcess(cmd, 0)

        with patch.dict(os.environ, RUA_GRASPGENX_ROOT=str(self.root)), patch("subprocess.run", run):
            poses = generate(self.target, self.background, seed=12, timeout=15)
        self.assertFalse(work[0].exists())
        npt.assert_array_equal(poses["grasp_world"], _pool()["grasp_world"])

    def test_invalid_input_never_runs_worker(self):
        with patch("subprocess.run") as worker:
            for target, bg in [(self.target[:99], self.background), (self.target, np.array([0, 1])),
                               (self.target, np.array([[0., np.nan, 0.]]))]:
                with self.assertRaises(ValueError):
                    generate(target, bg, root=self.root)
            worker.assert_not_called()

    def test_no_implicit_external_checkout(self):
        with patch.dict(os.environ, RUA_GRASPGENX_ROOT=""), patch("subprocess.run") as worker:
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                generate(self.target, self.background)
            worker.assert_not_called()
            self.memory.assert_not_called()

    def test_device_memory_and_model_checks_precede_launch(self):
        with patch("subprocess.run") as worker:
            self.memory.return_value = "2300\n"
            with self.assertRaisesRegex(RuntimeError, "VRAM.*2300 MiB available, 772 MiB short"):
                generate(self.target, self.background, root=self.root)
            self.assertIn("2", self.memory.call_args.args[0])
            self.memory.reset_mock()
            (self.root / "1_models/GraspGenX/release/dis/model.pth").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "weights"):
                generate(self.target, self.background, root=self.root)
            self.memory.assert_not_called()
            worker.assert_not_called()

    def test_worker_failure_and_cleanup(self):
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1, "worker error")) as worker:
            with self.assertRaisesRegex(RuntimeError, "worker error"):
                generate(self.target, np.empty((0, 3)), root=self.root)
            self.assertFalse(Path(worker.call_args.kwargs["cwd"]).exists())

    def test_timeout_also_removes_temp_files(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("generator", 1)) as worker:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                generate(self.target, self.background, root=self.root, timeout=1)
            self.assertFalse(Path(worker.call_args.kwargs["cwd"]).exists())

    def test_malformed_candidate_rejected(self):
        for key, index, value in [("pregrasp_world", (0, 2, 3), 0.8),
                                  ("grasp_world", (0, 2, 0), 1.),
                                  ("confidence", 0, np.nan)]:
            pool = _pool()
            pool[key][index] = value
            with self.assertRaises(ValueError):
                _check_poses(pool)


if __name__ == "__main__":
    unittest.main()
