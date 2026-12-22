"""CPU protocol tests for the optional AnyPlace client. No model is loaded."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rua_harness.vision import anyplace
from rua_harness.vision.anyplace import AnyPlaceUnavailable, enabled, predict, predict_with_stats


class AnyPlaceClientTests(TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.script = self.root / "protocol.py"
        self.script.touch()
        python = self.root / "python"
        python.symlink_to(sys.executable)
        env = patch.dict(os.environ, RUA_ANYPLACE_ENABLED="1", RUA_ANYPLACE_ROOT=str(self.root),
                         RUA_ANYPLACE_CHECKPOINT=__file__, RUA_ANYPLACE_PYTHON=sys.executable)
        worker = patch.object(anyplace, "_WORKER", self.script)
        for p in (env, worker):
            p.start()
            self.addCleanup(p.stop)
        self.source = np.random.default_rng(107).uniform(-.3, .2, (256, 3))
        self.target = self.source + [.05, .1, .87]

    def test_real_process_protocol_world_metres_stats_and_cleanup(self):
        # A protocol echo validates the wire format only, never model quality.
        self.script.write_text("""
from pathlib import Path
import os, sys
import numpy as np
assert sys.argv[1:] == ['--input', 'x.npz', '--output', 'y.npz']
assert os.environ['HF_HUB_OFFLINE'] == '1' and 'PYTHONPATH' not in os.environ
assert os.environ['RUA_ANYPLACE_ENABLED'] == '1'
root = Path(os.environ['RUA_ANYPLACE_ROOT'])
root.joinpath('cwd').write_text(str(Path.cwd()))
with np.load('x.npz', allow_pickle=False) as data:
    assert set(data.files) == {'source', 'target'}
    assert data['source'].dtype == data['target'].dtype == np.float32
    assert data['source'].shape == data['target'].shape == (256, 3)
    relative = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    relative[:, :3, 3] = (data['target'] - data['source'])[:2]
    relative[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    np.savez('y.npz', relative=relative, peak_allocated_bytes=1024)
""")
        poses, peak = predict_with_stats(self.source, self.target)
        self.assertEqual(peak, 1024)
        self.assertEqual(poses.shape, (2, 4, 4))
        np.testing.assert_allclose(poses[0, :3, 3], [.05, .1, .87], atol=1e-6)
        np.testing.assert_array_equal(poses[1, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertFalse(Path((self.root / "cwd").read_text()).exists())

    def test_default_off_and_missing_assets(self):
        with patch("subprocess.run") as run:
            for value in (None, "0", "true", "yes", " 1", ""):
                with self.subTest(value=value), patch.dict(os.environ):
                    if value is None:
                        del os.environ["RUA_ANYPLACE_ENABLED"]
                    else:
                        os.environ["RUA_ANYPLACE_ENABLED"] = value
                    self.assertFalse(enabled())
                    with self.assertRaisesRegex(AnyPlaceUnavailable, "disabled"):
                        predict(self.source, self.target)
            for key in ("RUA_ANYPLACE_ROOT", "RUA_ANYPLACE_CHECKPOINT", "RUA_ANYPLACE_PYTHON"):
                with self.subTest(key=key), patch.dict(os.environ, {key: ""}):
                    with self.assertRaisesRegex(AnyPlaceUnavailable, key):
                        predict(self.source, self.target)
            run.assert_not_called()

    def test_invalid_cloud_or_timeout_never_launches(self):
        with patch("subprocess.run") as run:
            for cloud in (np.ones((100, 3)), self.source[:, :2], self.source[:31], [1, 2, 3],
                          np.tile(self.source[:31], (3, 1)), np.arange(300).reshape(-1, 3),
                          [[1, 2, 3], [0]], self.source * np.nan, self.source * np.inf,
                          self.target * 1e50, self.target.astype(complex), self.target.astype(str)):
                for pair in ((cloud, self.target), (self.source, cloud)):
                    with self.assertRaises(AnyPlaceUnavailable):
                        predict(*pair)
            planar = self.target.copy()
            planar[:, 2] = .765
            with self.assertRaises(AnyPlaceUnavailable):
                predict(self.source, planar)
            for timeout in (None, False, float("nan"), float("inf"), 0, -1):
                with self.assertRaises(AnyPlaceUnavailable):
                    predict(self.source, self.target, timeout_s=timeout)
            run.assert_not_called()

    def test_timeout_and_nonzero_status_are_unavailable(self):
        for result, match in ((subprocess.TimeoutExpired("worker", 1), "timed out"),
                              (subprocess.CompletedProcess([], 3, "no cuda"), "no cuda")):
            with patch("subprocess.run", side_effect=[result]) as run:
                with self.assertRaisesRegex(AnyPlaceUnavailable, match):
                    predict(self.source, self.target, timeout_s=1)
                self.assertEqual(run.call_args.kwargs["timeout"], 1)
                self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())

    def test_absent_or_nonrigid_results_are_rejected(self):
        def run(cmd, *, cwd, **kwargs):
            self.assertEqual(cmd[0], str(self.root / "python"))
            self.temporary = Path(cwd)
            if archive is not None:
                np.savez(self.temporary / "y.npz", **archive)
            return subprocess.CompletedProcess(cmd, 0)

        good = np.eye(4)[None]
        invalid = [None, {}, dict(relative=good, peak_allocated_bytes=-1)]
        for value in (good[:0], good[0], good.astype(object), good * np.nan):
            invalid.append(dict(relative=value))
        for pos, value in [((1, 1), -1.), ((0, 0), .99), ((3, 2), .05), ((1, 3), np.inf)]:
            bad = np.eye(4)
            bad[pos] = value
            invalid.append(dict(relative=np.concatenate([good, bad[None]])))
        with patch.dict(os.environ, RUA_ANYPLACE_PYTHON=str(self.root / "python")), patch("subprocess.run", run):
            for archive in invalid:
                with self.assertRaises(AnyPlaceUnavailable):
                    predict(self.source, self.target)
                self.assertFalse(self.temporary.exists())
            archive = dict(relative=good)
            poses = predict(self.source, self.target)
        np.testing.assert_array_equal(poses, good)

    def test_synthetic_baseline_does_not_claim_inference(self):
        harness = Path(__file__).resolve().parents[1]
        for flag, code, status in [(["--geometry-only"], 0, "skipped"), ([], 2, "unavailable")]:
            result = subprocess.run(
                [sys.executable, "-B", harness / "scripts/smoke_anyplace.py", "--output", self.root, *flag],
                env=dict(os.environ, PYTHONPATH=str(harness / "src"), RUA_ANYPLACE_ENABLED="0"),
                capture_output=True, timeout=20, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            cases = json.loads((self.root / "report.json").read_text())["cases"]
            self.assertEqual([c["case"] for c in cases], ["platform", "tray", "socket"])
            for case in cases:
                self.assertTrue(case["geometry"]["any_fit"])
                self.assertEqual(case["anyplace"]["status"], status)
                self.assertNotIn("any_fit", case["anyplace"])
                with np.load(self.root / (case["case"] + ".npz")) as output:
                    self.assertNotIn("relative", output.files)
