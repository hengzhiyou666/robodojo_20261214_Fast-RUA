"""Standalone contact and camera tests. Run with PYTHONPATH=experiments."""
from types import SimpleNamespace
import unittest

import numpy as np

from solo_physics.world import OPEN, TABLE, World


SOURCE = (.130, .025)
DEST = (.000, -.082)


def _pose(xy, height, yaw=15.):
    """Top grasp, TCP +X down, closing along the short axis."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return np.array([[0., -s, c, xy[0]], [0., c, s, xy[1]],
                     [-1., 0., 0., TABLE + height], [0., 0., 0., 1.]])


class TestWorld(unittest.TestCase):
    def fixture(self, shape="box", **kwargs):
        dims = (.073 if shape == "box" else .038, .038, .036)
        world = World(SOURCE, dims, 15., DEST, (.120, .100, .030),
                      target_yaw=12., shape=shape, **kwargs)
        self.addCleanup(world.close)
        return world

    def approach(self, world, xy=SOURCE):
        world.move(_pose(xy, .120), .100)
        world.move(_pose(xy, .021), .450)
        world.grip(True, .450)

    def test_grip_lift_move_release_settle(self):
        for shape in ("box", "cylinder"):
            with self.subTest(shape=shape):
                world = self.fixture(shape)
                self.assertEqual(world.model.neq, 0)
                self.assertEqual(world.model.nu, 2)
                self.assertEqual(set(world.contacts), {"table"})
                self.assertAlmostEqual(world.gap_m, OPEN, delta=.0001)
                self.approach(world)
                world.move(_pose(SOURCE, .130), .600)
                self.assertEqual(set(world.contacts), {"pad1", "pad-1"})
                self.assertAlmostEqual(world.gap_m, .038, delta=.001)
                self.assertGreater(world.source_pose[2, 3], TABLE + .115)
                world.move(_pose(DEST, .130), .900)
                world.move(_pose(DEST, .0575), .600)
                self.assertEqual(set(world.contacts), {"pad1", "pad-1"})
                before = world.source_pose[2, 3]
                world.grip(False, .450)
                world.move(_pose(DEST, .120), .500)
                world.wait(.250)
                self.assertEqual(set(world.contacts), {"target"})
                self.assertGreater(before - world.source_pose[2, 3], .003)
                np.testing.assert_allclose(world.source_pose[:3, 3],
                                           [*DEST, TABLE + .048], atol=.001)

    def test_empty_grasp_leaves_object_on_table(self):
        world = self.fixture()
        start = world.source_pose.copy()
        miss = (.28, .05)
        self.approach(world, miss)
        world.move(_pose(miss, .130), .600)
        self.assertLess(world.gap_m, .001)
        self.assertEqual(set(world.contacts), {"table"})
        np.testing.assert_allclose(world.source_pose, start, atol=.0001)

    def test_frictionless_pads_touch_but_cannot_lift(self):
        world = self.fixture(friction=0.)
        self.approach(world)
        self.assertTrue({"pad1", "pad-1"}.issubset(world.contacts))
        world.move(_pose(SOURCE, .130), .600)
        self.assertEqual(set(world.contacts), {"table"})
        np.testing.assert_allclose(world.source_pose[:3, 3],
                                   [*SOURCE, TABLE + .018], atol=.001)

    def test_rgb_pinhole_and_recording(self):
        world = self.fixture(record=True)
        cam = SimpleNamespace(pose=np.eye(4), width=640, height=480,
                              fx=500., fy=500., cx=319.5, cy=239.5)
        cam.pose[:3, 3] = [*SOURCE, TABLE + .4]
        rgb = world.observe(cam)
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        y, x = np.where((rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 120) & (rgb[:, :, 2] < 50))
        np.testing.assert_allclose([x.mean(), y.mean()], [cam.cx, cam.cy], atol=1.)
        world.wait(.125)
        self.assertEqual(len(world.frames), 3)
        self.assertEqual(world.frames[0].shape, (540, 960, 3))
        # Switching render resolutions should preserve the sensor projection.
        cam.pose[:2, 3] += [.03, -.01]
        shifted = world.observe(cam)
        y, x = np.where((shifted[:, :, 0] > 180) & (shifted[:, :, 1] < 120)
                        & (shifted[:, :, 2] < 50))
        expected = np.array([cam.cx, cam.cy]) - np.array([.03, .01]) * cam.fx / (.4 - .036)
        np.testing.assert_allclose([x.mean(), y.mean()], expected, atol=2.)

    def test_invalid_input_rejected_before_moving(self):
        world = self.fixture()
        pose = _pose(SOURCE, .120)
        pose[:3, 0] *= -1.
        with self.assertRaises(ValueError):
            world.move(pose, .50)
        with self.assertRaises(ValueError):
            world.grip(True, 0.)
        with self.assertRaises(ValueError):
            self.fixture(mass=-1.)
