"""Synthetic dimensions and joint angles only. No bridge or robot actions."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rua_harness.motion import ik, rim
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.xpl.rim_vision import Rim


def _host():
    rig = ROBODOJO
    arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
    chains = {a: arm_chain(a, rig) for a in rig.arms}
    return SimpleNamespace(rig=rig, driver=SimpleNamespace(now=SimpleNamespace(arms=arms), chains=chains))


class TestRimMotion(unittest.TestCase):
    def setUp(self):
        self.host = _host()
        self.table = self.host.rig.table_z
        self.source = Rim(-0.23, -0.13, 0.075, self.table + 0.086)
        self.dest = (-0.14, -0.06, self.table + 0.01)

    def test_radial_deep_grasp_and_constant_pose_through_release(self):
        q = self.host.driver.now.arms["left"].joints.copy()
        with patch.object(ik, "line_path", wraps=ik.line_path) as lines:
            p = rim.plan(self.host, "left", self.source, self.dest)
        np.testing.assert_array_equal(q, self.host.driver.now.arms["left"].joints)
        rot = rotation_of(*p.angles)
        offset = np.subtract(p.grasp[:2], (self.source.x, self.source.y))
        radial = offset / np.linalg.norm(offset)
        self.assertLess(rot[:2, 0] @ radial, 0.)
        self.assertAlmostEqual(abs(rot[:2, 1] @ radial), np.linalg.norm(rot[:2, 1]))
        self.assertGreater(self.source.top - p.grasp[2], 0.02)
        self.assertLess(np.linalg.norm(offset), self.source.radius)
        self.assertEqual(p.pre[:2], p.grasp[:2])
        self.assertEqual(p.lift[:2], p.grasp[:2])
        self.assertGreater(p.lift[2] - p.grasp[2], self.source.top - self.table)
        np.testing.assert_allclose(p.place[:2], self.dest[:2] + offset)
        self.assertEqual(p.above[:2], p.place[:2])
        self.assertEqual(p.above[2], p.lift[2])
        reach = self.host.rig.tip_reach - self.host.rig.grasp_reach
        self.assertAlmostEqual(p.place[2] - p.grasp[2], self.dest[2] - self.table + reach / 2)
        for call, expected in zip(lines.call_args_list[-6:], [p.pre, p.grasp, p.lift, p.above, p.place, p.above]):
            np.testing.assert_allclose(call.args[3][:3, 3], expected)
            np.testing.assert_allclose(call.args[3][:3, :3], rot)
        self.assertGreaterEqual(lines.call_count, 6)

    def test_open_lower_fingertip_limits_depth_on_short_wall(self):
        source = Rim(0.23, -0.13, 0.056, self.table + 0.052)
        p = rim.plan(self.host, "right", source, None)
        rig = self.host.rig
        rot = rotation_of(*p.angles)
        dz = ((rig.tip_reach - rig.grasp_reach) * rot[2, 0]
              - (rig.gripper.open_gap_m / 2 + 0.004) * abs(rot[2, 1]))
        self.assertGreaterEqual(p.grasp[2] + dz - self.table, 0.012 - 1e-9)
        self.assertGreater(p.pre[2] + dz, source.top)
        self.assertGreaterEqual(source.top - p.grasp[2], 0.015 - 1e-9)
        self.assertIsNone(p.place)
        self.assertIsNone(p.above)

    def test_short_vessel_uses_more_upright_pinch_without_relaxing_clearance(self):
        for height, radius in [(.049, .060), (.045, .065)]:
            source = Rim(.23, -.13, radius, self.table + height)
            p = rim.plan(self.host, "right", source, None)
            flare = math.atan(radius / (3 * height))
            self.assertLess(90 - p.angles[0], math.degrees(flare) / 2)
            depth = source.top - p.grasp[2]
            self.assertAlmostEqual(math.dist(p.grasp[:2], (source.x, source.y)),
                                   radius - depth * math.tan(flare))
            h, effective, _ = rim.grasp_metrics(self.host.rig, [p.grasp],
                                               [rotation_of(*p.angles)], source.top)
            self.assertGreaterEqual(h[0], .012 - 1e-9)
            self.assertGreaterEqual(effective[0], .015)

    def test_table_collision_rejected_before_scoring(self):
        unsafe = rim.Plan((-.18, -.13, self.table + .12),
                          (-.18, -.13, self.table + .025),
                          (-.18, -.13, self.table + .19), (60., 0., 90.))
        with (patch.object(rim, "_candidates", return_value=[unsafe]),
              patch.object(rim, "_reachable") as reachable,
              self.assertRaisesRegex(ValueError, "table")):
            rim.plan(self.host, "left", self.source, None, score=lambda _: self.fail("unsafe input"))
        reachable.assert_not_called()

    def test_solved_path_can_fail_independently_of_contact(self):
        p = rim.plan(self.host, "left", self.source, None)
        chain = self.host.driver.chains["left"]
        q = self.host.driver.now.arms["left"].joints
        other = rim.link_points(self.host.driver.chains["right"], self.host.driver.now.arms["right"].joints)

        def obstruct_one_waypoint(rig, points, rotations):
            self.assertGreater(len(points), 2)
            heights = np.full(len(points), .1)
            heights[1] = -.001
            return heights

        with patch("rua_harness.motion.grasp_geometry.table_clearance", side_effect=obstruct_one_waypoint) as guard:
            self.assertFalse(rim._reachable(chain, q, other, p))
            guard.assert_called_once()

    def test_retreat_clears_rim_on_raised_support(self):
        support = self.table + 0.092
        p = rim.plan(self.host, "left", self.source, (-0.21, -0.13, support))
        self.assertGreaterEqual(p.above[2] - p.place[2], p.pre[2] - p.grasp[2] - 1e-9)

    def test_observed_wall_angle_is_preferred(self):
        source = SimpleNamespace(**vars(self.source), flare_deg=22.)
        p = rim.plan(self.host, "left", source, None)
        self.assertAlmostEqual(p.angles[0], 68.)
        depth = source.top - p.grasp[2]
        self.assertAlmostEqual(math.dist(p.grasp[:2], (source.x, source.y)),
                               source.radius - depth * math.tan(math.radians(22.)))

    def test_scores_are_batched_and_cannot_override_ik(self):
        batches = []

        def score(points):
            batches.append(points)
            return [point[0] for point in points]

        with patch.object(rim, "_reachable", side_effect=[False, True]) as reachable:
            p = rim.plan(self.host, "left", self.source, None, score=score)
        self.assertEqual(len(batches), 1)
        self.assertEqual(len(batches[0]), len(set(batches[0])))
        self.assertIn(p.grasp, batches[0])
        self.assertEqual(reachable.call_count, 2)
        self.assertEqual(p, reachable.call_args.args[-1])

    def test_weak_vote_keeps_its_depth_penalty(self):
        with patch.object(rim, "_reachable", return_value=True):
            baseline = rim.plan(self.host, "left", self.source, None)

            def weak(points):
                return [0. if p == baseline.grasp else 1.e-6 for p in points]

            result = rim.plan(self.host, "left", self.source, None, score=weak)
            self.assertEqual(result, baseline)

    def test_too_shallow_narrow_or_nonfinite(self):
        for radius, height in [(0.065, 0.021), (0.056, 0.040), (0.017, 0.095), (math.nan, 0.1)]:
            with self.subTest(radius=radius, height=height), self.assertRaises(ValueError):
                rim.plan(self.host, "left", Rim(-0.2, -0.1, radius, self.table + height), None)

    def test_unreachable_support(self):
        with self.assertRaises(ValueError):
            rim.plan(self.host, "left", self.source, (1.6, 1.7, self.table))

    def test_other_arm_in_the_way(self):
        # Superimpose the two FK chains to force an immediate gap violation.
        self.host.driver.chains["right"] = self.host.driver.chains["left"]
        with self.assertRaisesRegex(ValueError, "arms"):
            rim.plan(self.host, "left", self.source, self.dest)
